#!/usr/bin/env python3
"""Controls for inheritance structure and the maturity/helper-window coupling."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
_SYS_CONF = os.sysconf
try:
    os.sysconf("SC_SEM_NSEMS_MAX")
except (PermissionError, ValueError):
    # Some sandboxed macOS runtimes deny this semaphore-limit query.
    def _safe_sysconf(name):
        if name == "SC_SEM_NSEMS_MAX":
            return 256
        return _SYS_CONF(name)
    os.sysconf = _safe_sysconf
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from childhood_first.model import ModelParameters, run

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = dict(
    n_demes=10, n_initial=20, K_deme=120.0, founder_B=5.0,
    L_founder_high=6.0, T0=4, max_states=200,
    knowledge_return_absolute=True, tech_value_coef=1.0, beta=5e-5, lam=0.5,
    fec_knowledge_coef=0.12, innov_mastery=0.7,
    help_indep=3.0, help_coef=0.0, help_fec_coef=6.0, help_kin=True,
    help_prod_saturate=True, help_prod_tau=2.0, compounding_fecundity_return=True,
    help_cost_coef=0.02,
)


def worker(job):
    control, value, seed, years = job
    overrides = {}
    if control == "inheritance":
        overrides["maternal_inheritance_weight"] = value
    else:
        overrides["helper_duration_cap"] = None if value < 0 else value
    result = run("ordered", seed, years, params=ModelParameters(**BASE, **overrides))
    return {
        "control": control,
        "value": value,
        "seed": seed,
        "L": result["mean_L_adult"],
        "T": result["T_final"],
        "B": result["mean_B"],
        "extinct": bool(result["extinct"]),
        "pop": result["total_pop"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed-start", type=int, default=9800)
    ap.add_argument("--years", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    jobs = []
    for weight in (1.0, 0.75, 0.5, 0.25):
        jobs.extend(("inheritance", weight, seed, args.years) for seed in seeds)
    # -1 denotes the uncapped paper model. Other values cap helper-years
    # after the independence threshold while allowing L to evolve freely.
    for cap in (-1.0, 2.0, 4.0, 6.0):
        jobs.extend(("helper_cap", cap, seed, args.years) for seed in seeds)

    out = os.path.join(REPO, "results", "raw", "robustness_controls.jsonl")
    started = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(worker, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if i % args.workers == 0:
                print(f"[{int(time.time()-started)}s] {i}/{len(jobs)}", flush=True)

    rows.sort(key=lambda r: (r["control"], r["value"], r["seed"]))
    with open(out, "w") as stream:
        for row in rows:
            stream.write("RESULT_JSON:" + json.dumps(row) + "\n")
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
