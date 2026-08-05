#!/usr/bin/env python3
"""Decouple transmission of maturity timing from brain size.

The original inheritance control applies one maternal weight to every evolving
trait. This factorial asks whether the modeled childhood-first response requires
maternal-only transmission of all traits, or specifically high-fidelity
transmission of maturity timing L.

The 0.5 condition is deliberately described as a blending-inheritance proxy.
Each birth averages the mother's trait value with that of a sampled same-deme
adult; it is not a Mendelian diploid model and the weight is not genetic
relatedness.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

_SYS_CONF = os.sysconf
try:
    os.sysconf("SC_SEM_NSEMS_MAX")
except (PermissionError, ValueError):
    def _safe_sysconf(name):
        if name == "SC_SEM_NSEMS_MAX":
            return 256
        return _SYS_CONF(name)
    os.sysconf = _safe_sysconf

from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from childhood_first.model import ModelParameters, run

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# This is the focal take-off configuration used in the inheritance sweep and
# the B/L/T coupling analysis. The shuffled learning_schedule produces substantial B
# expansion at maternal-only transmission, making it the informative stress
# test for the brain response.
BASE = dict(
    n_demes=10, n_initial=20, K_deme=120.0, founder_B=5.0,
    L_founder_high=6.0, T0=4, max_states=200,
    knowledge_return_absolute=True, tech_value_coef=1.0, beta=5e-5, lam=0.5,
    fec_knowledge_coef=0.12, innov_mastery=0.7,
    help_indep=3.0, help_coef=0.0, help_fec_coef=6.0, help_kin=True,
    help_prod_saturate=True, help_prod_tau=2.0, compounding_fecundity_return=True,
    help_cost_coef=0.02,
)

# B = brain size, L = age at maturity, S = social-learning propensity.
MODES = {
    "all_maternal": (1.0, 1.0, 1.0),
    "all_mixed": (0.5, 0.5, 0.5),
    "L_maternal_only": (0.5, 1.0, 0.5),
    "B_maternal_only": (1.0, 0.5, 0.5),
}


def worker(job):
    mode, weights, learning_schedule, seed, years = job
    wB, wL, wS = weights
    params = ModelParameters(
        **BASE,
        maternal_inheritance_weight=1.0,
        maternal_inheritance_weight_B=wB,
        maternal_inheritance_weight_L=wL,
        maternal_inheritance_weight_S=wS,
    )
    result = run(learning_schedule, seed, years, params=params)
    return {
        "mode": mode,
        "learning_schedule": learning_schedule,
        "seed": seed,
        "years": years,
        "maternal_weight_B": wB,
        "maternal_weight_L": wL,
        "maternal_weight_S": wS,
        "L": result["mean_L_adult"],
        "T": result["T_final"],
        "B": result["mean_B"],
        "S": result["mean_S"],
        "extinct": bool(result["extinct"]),
        "pop": result["total_pop"],
    }


def qsummary(rows, key):
    values = np.asarray(
        [row[key] for row in rows if not row["extinct"] and np.isfinite(row[key])],
        dtype=float,
    )
    if values.size == 0:
        return None
    q1, med, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    return float(med), float(q1), float(q3)


def fmt(summary):
    if summary is None:
        return "NA"
    med, q1, q3 = summary
    return f"{med:.2f} [{q1:.2f}, {q3:.2f}]"


def paired_median_difference(rows, learning_schedule, mode, key):
    by_cell = {(r["mode"], r["seed"]): r for r in rows if r["learning_schedule"] == learning_schedule}
    diffs = []
    for seed in sorted({r["seed"] for r in rows if r["learning_schedule"] == learning_schedule}):
        focal = by_cell.get((mode, seed))
        reference = by_cell.get(("all_maternal", seed))
        if focal and reference and not focal["extinct"] and not reference["extinct"]:
            if np.isfinite(focal[key]) and np.isfinite(reference[key]):
                diffs.append(float(focal[key] - reference[key]))
    return float(np.median(diffs)) if diffs else None


def write_summary(rows, path):
    cells = defaultdict(list)
    for row in rows:
        cells[(row["learning_schedule"], row["mode"])].append(row)

    lines = [
        "# Decoupled-inheritance sensitivity analysis",
        "",
        "The maternal weight is a trait-transmission parameter, not a coefficient "
        "of genetic relatedness. A weight of 0.5 averages the mother's trait value "
        "with that of one sampled same-deme reproductive adult at each birth. "
        "This is blending inheritance: it does not implement alleles, "
        "recombination, segregation variance, a persistent co-parent, or a sexual "
        "pedigree.",
        "",
        "Values are medians [interquartile range] across independent populations. "
        "Δ columns are paired median differences from `all_maternal` "
        "using the same random seeds.",
        "",
        "| Learning schedule | Mode (B/L/S maternal weights) | L | ΔL | T | ΔT | B | ΔB | Extinct |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for learning_schedule in ("ordered", "shuffled"):
        for mode, weights in MODES.items():
            rr = cells[(learning_schedule, mode)]
            deltas = [
                paired_median_difference(rows, learning_schedule, mode, key)
                for key in ("L", "T", "B")
            ]
            delta_text = ["NA" if value is None else f"{value:+.2f}" for value in deltas]
            extinct = sum(row["extinct"] for row in rr)
            lines.append(
                f"| {learning_schedule} | {mode} ({weights[0]:.1f}/{weights[1]:.1f}/{weights[2]:.1f}) "
                f"| {fmt(qsummary(rr, 'L'))} | {delta_text[0]} "
                f"| {fmt(qsummary(rr, 'T'))} | {delta_text[1]} "
                f"| {fmt(qsummary(rr, 'B'))} | {delta_text[2]} "
                f"| {extinct}/{len(rr)} |"
            )
    lines.extend([
        "",
        "Interpretation rule: `L_maternal_only` directly tests whether high-fidelity "
        "transmission of maturity timing is sufficient when B and S use 0.5 mixing. "
        "`B_maternal_only` is the converse specificity control. Results localize the "
        "model's transmission requirement; they do not turn the proxy into a genetic "
        "or gene–culture coevolution model.",
        "",
    ])
    with open(path, "w") as stream:
        stream.write("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=12000)
    parser.add_argument("--years", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    seeds = range(args.seed_start, args.seed_start + args.seeds)
    jobs = [
        (mode, weights, learning_schedule, seed, args.years)
        for mode, weights in MODES.items()
        for learning_schedule in ("ordered", "shuffled")
        for seed in seeds
    ]
    raw_path = os.path.join(REPO, "results", "raw", "decoupled_inheritance.jsonl")
    summary_path = os.path.join(REPO, "results", "decoupled_inheritance_summary.md")
    started = time.time()
    rows = []
    print(f"[decoupled inheritance] {len(jobs)} runs; {args.years} years", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(worker, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if i % args.workers == 0:
                print(f"[{int(time.time() - started)}s] {i}/{len(jobs)}", flush=True)

    rows.sort(key=lambda r: (r["learning_schedule"], r["mode"], r["seed"]))
    with open(raw_path, "w") as stream:
        for row in rows:
            stream.write("RESULT_JSON:" + json.dumps(row) + "\n")
    write_summary(rows, summary_path)
    print(f"wrote {len(rows)} rows -> {raw_path}", flush=True)
    print(f"wrote summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
