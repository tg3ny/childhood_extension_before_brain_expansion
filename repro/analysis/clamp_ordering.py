#!/usr/bin/env python3
"""Trait-clamp intervention test for the canonical model.

Hold age at maturity (L) short or long, or brain size (B) small or large, while
leaving the other traits free to evolve. Endpoint comparisons test necessary
and sufficient conditions within the model.

    python3 analysis/clamp_ordering.py --seeds 100 --years 8000
"""
from __future__ import annotations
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
# take-off regime (as in the coupling analysis), kin help through the fecundity channel
BASE = dict(n_demes=10, n_initial=20, K_deme=120.0, founder_B=5.0, L_founder_high=6.0, T0=4, max_states=200,
            knowledge_return_absolute=True, tech_value_coef=1.0, beta=5e-5, lam=0.5,
            fec_knowledge_coef=0.12, innov_mastery=0.7,
            help_indep=3.0, help_coef=6.0, help_fec_coef=6.0, help_kin=True,
            help_prod_saturate=True, help_prod_tau=2.0, compounding_fecundity_return=True,
            help_cost_coef=0.02)

ARMS = [
    ("free",         {}),                       # baseline take-off (no clamp)
    ("clamp_L_short", {"clamp_L": 3.0}),         # hold childhood short  -> take-off should fail
    ("clamp_L_long",  {"clamp_L": 15.0}),        # hold childhood long   -> take-off should proceed
    ("clamp_B_small", {"clamp_B": 2.0}),         # hold brain small      -> childhood should still rise
    ("clamp_B_large", {"clamp_B": 25.0}),        # hold brain large      -> childhood rises; T grows
]


def _worker(job):
    arm, over, learning_schedule, seed, years = job
    p = ModelParameters(**BASE, **over)
    r = run(learning_schedule, seed, years, params=p)
    return {"arm": arm, "learning_schedule": learning_schedule, "seed": seed,
            "L": r["mean_L"], "L_adult": r["mean_L_adult"], "T": r["T_final"], "B": r["mean_B"],
            "extinct": bool(r["extinct"]), "pop": r["total_pop"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=8000)
    ap.add_argument("--years", type=int, default=8000)
    ap.add_argument("--learning_schedule", default="ordered")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    jobs = [(arm, over, args.learning_schedule, s, args.years) for (arm, over) in ARMS for s in seeds]
    out = os.path.join(_REPO, "results", "raw", "clamp_ordering.jsonl")
    t0 = time.time(); done = 0; rows = []
    print(f"[clamp] {len(jobs)} runs ({len(ARMS)} arms x {args.seeds} seeds), {args.learning_schedule}, {args.years} yr", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_worker, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result(); done += 1
            rows.append(r)
            if done % args.workers == 0 or done == len(jobs):
                print(
                    f"[{int(time.time()-t0)}s] {done}/{len(jobs)} "
                    f"(latest: {r['arm']} s{r['seed']} "
                    f"L_ad={r['L_adult'] and round(r['L_adult'],1)})",
                    flush=True,
                )
    arm_order = {arm: i for i, (arm, _) in enumerate(ARMS)}
    rows.sort(key=lambda r: (arm_order[r["arm"]], r["seed"]))
    with open(out, "w") as stream:
        for row in rows:
            stream.write("RESULT_JSON:" + json.dumps(row) + "\n")
    # summary
    def med(arm, key):
        v = [r[key] for r in rows if r["arm"] == arm and not r["extinct"] and r[key] == r[key]]
        return round(float(np.median(v)), 1) if v else None
    print("\n=== CLAMP-INTERVENTION ORDERING (medians; adult-measured L and B) ===")
    print(f"{'arm':>14} | {'L(all)':>7} {'L(adult)':>8} {'T':>5} {'B':>6} {'extinct':>8}")
    for arm, _ in ARMS:
        ext = sum(1 for r in rows if r["arm"] == arm and r["extinct"])
        n = sum(1 for r in rows if r["arm"] == arm)
        print(f"{arm:>14} | {str(med(arm,'L')):>7} {str(med(arm,'L_adult')):>8} "
              f"{str(med(arm,'T')):>5} {str(med(arm,'B')):>6} {str(ext)+'/'+str(n):>8}")
    print("\nREAD: childhood-first = (clamp_L_short kills the T/B take-off) AND (clamp_B_small leaves "
          "childhood rising). Brain-first would be the opposite asymmetry.")


if __name__ == "__main__":
    main()
