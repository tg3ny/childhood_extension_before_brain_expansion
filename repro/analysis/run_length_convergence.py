#!/usr/bin/env python3
"""Matched-horizon convergence test for the focal recipient-routing result.

Each stochastic population is run once for 12,000 model-years. Adult maturity,
brain size, technology, mean maternal age at birth, and the approximate number
of maternal generation intervals are recorded after 4,000, 8,000, and 12,000
model-years. Using one uninterrupted run
per seed makes the earlier checkpoints exact prefixes of the later one.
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
from childhood_first import ModelParameters, run


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINTS = (4000, 8000, 12000)
LEARNING_SCHEDULES = ("ordered", "shuffled")
ROUTES = {
    "off": {"help_fec_coef": 0.0, "help_kin": True},
    "pooled": {"help_fec_coef": 4.0, "help_kin": False},
    "own-mother": {"help_fec_coef": 4.0, "help_kin": True},
}
BASE = dict(
    n_demes=10,
    n_initial=20,
    K_deme=120.0,
    founder_B=5.0,
    L_founder_high=6.0,
    T0=4,
    max_states=200,
    tech_value_coef=0.4,
    help_indep=3.0,
    help_coef=0.0,
    help_prod_saturate=True,
    compounding_fecundity_return=True,
    help_cost_coef=0.02,
)


def worker(job):
    route, learning_schedule, seed = job
    snapshots = []

    def callback(year, record):
        horizon = year + 1
        if horizon in CHECKPOINTS:
            snapshots.append(
                {
                    "route": route,
                    "learning_schedule": learning_schedule,
                    "seed": seed,
                    "horizon_years": horizon,
                    "L": record["mean_L_adult"],
                    "B": record["mean_B"],
                    "T": record["T"],
                    "pop": record["pop"],
                    "mean_maternal_age_at_birth": record["mean_maternal_age_at_birth"],
                    "maternal_generation_count_equivalent": record[
                        "maternal_generation_count_equivalent"
                    ],
                    "extinct": False,
                }
            )

    params = ModelParameters(**BASE, **ROUTES[route])
    result = run(learning_schedule, seed, max(CHECKPOINTS), params=params, on_year=callback)
    if result["extinct"] and len(snapshots) < len(CHECKPOINTS):
        completed = {row["horizon_years"] for row in snapshots}
        for horizon in CHECKPOINTS:
            if horizon not in completed:
                snapshots.append(
                    {
                        "route": route,
                        "learning_schedule": learning_schedule,
                        "seed": seed,
                        "horizon_years": horizon,
                        "L": float("nan"),
                        "B": float("nan"),
                        "T": float("nan"),
                        "pop": 0,
                        "mean_maternal_age_at_birth": float("nan"),
                        "maternal_generation_count_equivalent": float("nan"),
                        "extinct": True,
                    }
                )
    return snapshots


def bootstrap_median_ci(values, seed):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(20_000, values.size), replace=True)
    medians = np.median(samples, axis=1)
    low, high = np.quantile(medians, [0.025, 0.975])
    return float(np.median(values)), float(low), float(high)


def fmt(value, digits=2):
    return "NA" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def write_summary(rows, path):
    cells = defaultdict(list)
    for row in rows:
        cells[(row["learning_schedule"], row["horizon_years"], row["route"])].append(row)

    lines = [
        "# Run-length convergence analysis",
        "",
        "Each population was followed continuously for 12,000 model-years, with the "
        "4,000- and 8,000-model-year records taken from the same stochastic trajectory. "
        "Values are medians across matched seeds. The 95% interval is a "
        "nonparametric bootstrap interval for the paired median "
        "own-mother-minus-pooled maturity contrast.",
        "",
        "| Learning schedule | Horizon (model-years) | No help L | Pooled L | Own-mother L | Paired ΔL [95% CI] | Predicted sign | Maternal age at birth (no help / own mother) | Approx. maternal generation intervals (no help / own mother) | Own-mother T | Own-mother B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for schedule_i, learning_schedule in enumerate(LEARNING_SCHEDULES):
        for horizon_i, horizon in enumerate(CHECKPOINTS):
            by_route = {}
            for route in ROUTES:
                live = [
                    row
                    for row in cells[(learning_schedule, horizon, route)]
                    if not row["extinct"] and np.isfinite(row["L"])
                ]
                by_route[route] = {row["seed"]: row for row in live}
            shared = sorted(set(by_route["own-mother"]) & set(by_route["pooled"]))
            differences = [
                by_route["own-mother"][seed]["L"]
                - by_route["pooled"][seed]["L"]
                for seed in shared
            ]
            median_diff, low, high = bootstrap_median_ci(
                differences, 20260727 + 100 * schedule_i + horizon_i
            )
            own = list(by_route["own-mother"].values())
            med = lambda route, key: float(
                np.median([row[key] for row in by_route[route].values()])
            )
            own_age = float(
                np.median([row["mean_maternal_age_at_birth"] for row in own])
            )
            off = list(by_route["off"].values())
            off_age = float(
                np.median([row["mean_maternal_age_at_birth"] for row in off])
            )
            own_generations = float(
                np.median(
                    [row["maternal_generation_count_equivalent"] for row in own]
                )
            )
            off_generations = float(
                np.median(
                    [row["maternal_generation_count_equivalent"] for row in off]
                )
            )
            lines.append(
                f"| {learning_schedule} | {horizon} "
                f"| {med('off', 'L'):.2f} | {med('pooled', 'L'):.2f} "
                f"| {med('own-mother', 'L'):.2f} "
                f"| {fmt(median_diff)} [{fmt(low)}, {fmt(high)}] "
                f"| {sum(value > 0 for value in differences)}/{len(differences)} "
                f"| {off_age:.2f} / {own_age:.2f} "
                f"| {off_generations:.1f} / {own_generations:.1f} "
                f"| {med('own-mother', 'T'):.1f} "
                f"| {med('own-mother', 'B'):.2f} |"
            )
    lines.extend(
        [
            "",
            "Interpretation: one model-year executes one annual event cycle but is not "
            "calibrated to archaeological or historical calendar time. The maternal "
            "generation interval is the mean age of mothers "
            "at birth. Dividing elapsed model-years by this interval approximates the "
            "number of mother-to-offspring intervals along a lineage; it is not a count "
            "of births, coexisting family lines, whole-population replacements, or "
            "replicates. Maturity values and paired routing effects are compared at "
            "prespecified fixed horizons. Technology is a ratchet and its endpoint is "
            "not treated as an equilibrium. Brain values are likewise reported as "
            "fixed-horizon outcomes rather than convergence claims.",
            "",
        ]
    )
    with open(path, "w") as stream:
        stream.write("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=15000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    seeds = range(args.seed_start, args.seed_start + args.seeds)
    jobs = [
        (route, learning_schedule, seed)
        for route in ROUTES
        for learning_schedule in LEARNING_SCHEDULES
        for seed in seeds
    ]
    raw_path = os.path.join(REPO, "results", "raw", "run_length_convergence.jsonl")
    summary_path = os.path.join(REPO, "results", "run_length_convergence_summary.md")
    started = time.time()
    rows = []
    print(
        f"[convergence] {len(jobs)} populations x {max(CHECKPOINTS)} years; "
        f"{len(CHECKPOINTS)} matched checkpoints",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(worker, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            if i % args.workers == 0:
                print(f"[{int(time.time() - started)}s] {i}/{len(jobs)}", flush=True)

    route_order = {route: i for i, route in enumerate(ROUTES)}
    rows.sort(
        key=lambda row: (
            row["learning_schedule"],
            row["horizon_years"],
            route_order[row["route"]],
            row["seed"],
        )
    )
    with open(raw_path, "w") as stream:
        for row in rows:
            stream.write("RESULT_JSON:" + json.dumps(row) + "\n")
    write_summary(rows, summary_path)
    print(f"wrote {len(rows)} checkpoint rows -> {raw_path}", flush=True)
    print(f"wrote summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
