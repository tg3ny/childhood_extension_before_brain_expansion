#!/usr/bin/env python3
"""Recipient-routing factorial and helper-cost gradient.

Demographic functions and initial conditions are held fixed while the
recipient rule changes. Realized production is measured rather than assumed
to be dose-matched across treatments. The script runs a routing-by-channel
factorial and a helper-cost gradient for own-mother fecundity benefits.

    python3 analysis/routing_channel_factorial.py --seeds 100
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
BASE = dict(n_demes=10, n_initial=20, K_deme=120.0, founder_B=5.0, L_founder_high=6.0, T0=4, max_states=200,
            tech_value_coef=0.4, help_indep=3.0,
            help_prod_saturate=True, help_prod_tau=2.0,
            compounding_fecundity_return=True)
BENEFITS = [0.0, 2.0, 4.0, 6.0]
LEARNING_SCHEDULE = "shuffled"


def cell(benefit, kin, channel, cost, seed):
    """channel in {'fecundity','survival'}; kin bool; cost float."""
    over = dict(help_kin=kin, help_cost_coef=cost)
    if channel == "fecundity":
        over.update(help_fec_coef=benefit, help_coef=0.0)
    else:
        over.update(help_coef=benefit, help_fec_coef=0.0)
    r = run(LEARNING_SCHEDULE, seed, 8000, params=ModelParameters(**BASE, **over))
    return {"benefit": benefit, "kin": kin, "channel": channel, "cost": cost, "seed": seed,
            "L": r["mean_L_adult"], "extinct": bool(r["extinct"]), "pop": r["total_pop"],
            "production_per_year": r["production_per_year"],
            "maternal_help_per_mother_year": r["maternal_help_per_mother_year"],
            "expected_birth_gain_per_mother_year": r["expected_birth_gain_per_mother_year"],
            "births_per_mother_year": r["births_per_mother_year"],
            "survival_help_per_year": r["survival_help_per_year"],
            "helper_cost_hazard_per_year": r["helper_cost_hazard_per_year"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=7100)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    jobs = []
    # (1) routing-by-benefit sweep on the fecundity channel.
    for benefit in BENEFITS:
        kins = (True,) if benefit == 0 else (True, False)
        for kin in kins:
            for s in seeds:
                jobs.append(("routing", benefit, kin, "fecundity", 0.02, s))
    # (2) clean channel control at the strongest benefit and the same low cost.
    for kin in (True, False):
        for ch in ("fecundity", "survival"):
            for s in seeds:
                jobs.append(("2x2", 6.0, kin, ch, 0.02, s))
    # (3) cost gradient, kin fecundity arm
    for c in (0.0, 0.02, 0.05, 0.1, 0.2):
        for s in seeds:
            jobs.append(("cost", 6.0, True, "fecundity", c, s))
    out = os.path.join(_REPO, "results", "raw", "routing_channel_factorial.jsonl")
    t0 = time.time(); done = 0; rows = []
    print(f"[factorial] {len(jobs)} runs, {LEARNING_SCHEDULE}, benefits {BENEFITS}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(cell, b, kin, ch, c, s): tag for (tag, b, kin, ch, c, s) in jobs}
        for fut in as_completed(futs):
            r = fut.result(); r["tag"] = futs[fut]; done += 1
            rows.append(r)
            if done % 6 == 0:
                print(f"[{int(time.time()-t0)}s] {done}/{len(jobs)}", flush=True)
    rows.sort(key=lambda r: (r["tag"], r["benefit"], r["kin"], r["channel"], r["cost"], r["seed"]))
    with open(out, "w") as stream:
        for row in rows:
            stream.write("RESULT_JSON:" + json.dumps(row) + "\n")
    def med(pred):
        v = [r["L"] for r in rows if pred(r) and not r["extinct"]]
        return round(float(np.median(v)), 2) if v else None
    print("\n=== Clean 2x2 (same channel functions; routing differs); cost 0.02 ===")
    for kin in (True, False):
        for ch in ("fecundity", "survival"):
            print(f"  {'kin   ' if kin else 'pooled'} | {ch:>9} | L = "
                  f"{med(lambda r,k=kin,c=ch: r['tag']=='2x2' and r['kin']==k and r['channel']==c)}")
    kf = med(lambda r: r['tag']=='2x2' and r['kin'] and r['channel']=='fecundity')
    pf = med(lambda r: r['tag']=='2x2' and (not r['kin']) and r['channel']=='fecundity')
    if kf and pf:
        print(f"  -> routing effect (kin - pooled) on the fecundity channel = {round(kf-pf,2)}")
    print("\n=== Helper-cost gradient, kin fecundity arm ===")
    for c in (0.0, 0.02, 0.05, 0.1, 0.2):
        print(f"  cost {c:>4} | L = {med(lambda r,cc=c: r['tag']=='cost' and abs(r['cost']-cc)<1e-9)}")


if __name__ == "__main__":
    main()
