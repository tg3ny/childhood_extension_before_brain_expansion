#!/usr/bin/env python3
"""Map evolved maturity over helping benefits and helper survival costs.

The main configuration uses maternal trait inheritance, which maximizes
within-lineage assortment. No cell is treated as biologically calibrated.
The two runs compare compounding and saturating fecundity returns.

    python3 analysis/cost_benefit_map.py --engine compounding
    python3 analysis/cost_benefit_map.py --engine saturating
"""
import argparse, json, os, sys, time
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
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from childhood_first.model import ModelParameters, run

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = dict(n_demes=10, n_initial=20, K_deme=120.0, founder_B=5.0, L_founder_high=6.0, T0=4, max_states=200,
            tech_value_coef=0.4, help_indep=3.0, help_coef=0.0, help_kin=True,
            help_prod_saturate=True, help_prod_tau=2.0)
BENEFITS = [2.0, 3.0, 4.0, 6.0]
COSTS = [0.0, 0.02, 0.05, 0.1]
LEARNING_SCHEDULE = "shuffled"


def worker(job):
    b, c, seed, engine = job
    r = run(LEARNING_SCHEDULE, seed, 8000, params=ModelParameters(
        **BASE, help_fec_coef=b, help_cost_coef=c,
        compounding_fecundity_return=(engine == "compounding")))
    return {"benefit": b, "cost": c, "seed": seed, "L": r["mean_L_adult"], "extinct": bool(r["extinct"])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["compounding", "saturating"], required=True)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed-start", type=int, default=9300)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    jobs = [(b, c, s, args.engine) for b in BENEFITS for c in COSTS for s in seeds]
    out = os.path.join(_REPO, "results", "raw", f"cost_benefit_map_{args.engine}.jsonl")
    t0 = time.time(); done = 0; rows = []
    print(f"[map] {len(jobs)} runs, {args.engine} fecundity, {LEARNING_SCHEDULE}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(worker, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result(); done += 1
            rows.append(r)
            if done % 8 == 0:
                print(f"[{int(time.time()-t0)}s] {done}/{len(jobs)}", flush=True)
    rows.sort(key=lambda r: (r["benefit"], r["cost"], r["seed"]))
    with open(out, "w") as stream:
        for row in rows:
            stream.write("RESULT_JSON:" + json.dumps(row) + "\n")
    def med(b, c):
        v = [r["L"] for r in rows if abs(r["benefit"]-b) < 1e-9 and abs(r["cost"]-c) < 1e-9 and not r["extinct"]]
        return round(float(np.median(v)), 1) if v else None
    print(f"\n=== L over (fecundity benefit x helper cost); {args.engine} fecundity ===")
    print("benefit\\cost | " + " ".join(f"{c:>6}" for c in COSTS))
    for b in BENEFITS:
        print(f"{b:>11} | " + " ".join(f"{str(med(b,c)):>6}" for c in COSTS))
    print("\nREAD: delayed maturity requires sufficient benefit and low cost in this "
          "dimensionless parameterization; empirical calibration is a separate task.")


if __name__ == "__main__":
    main()
