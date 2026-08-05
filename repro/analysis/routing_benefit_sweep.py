#!/usr/bin/env python3
"""Recipient-routing and fecundity-benefit sweep.

The three conditions are help off, help pooled among mothers in a deme, and
help routed to a juvenile's own mother. Help changes fecundity and imposes a
low helper-survival cost; no maternal-survival benefit is enabled. The sweep
varies fecundity returns while holding other settings fixed.

    python3 analysis/routing_benefit_sweep.py --strengths 0 1 2 4 --years 8000 --seeds 100
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import defaultdict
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

try:
    from childhood_first.model import ModelParameters, run
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from childhood_first.model import ModelParameters, run  # type: ignore

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _worker(job):
    strength, kin, learning_schedule, seed, args = job
    p = ModelParameters(
        n_demes=args.n_demes, n_initial=args.n_initial, K_deme=args.k_deme,
        founder_B=args.founder_b, L_founder_high=args.l_founder_high,
        T0=args.t0, max_states=args.max_states, tech_value_coef=args.tvc,
        help_indep=args.help_indep, help_coef=0.0, help_fec_coef=strength, help_kin=bool(kin),
        help_prod_saturate=True, compounding_fecundity_return=True, help_cost_coef=0.02,
    )
    traj = []
    def cb(y, rec):
        if y % args.thin:
            return
        traj.append({"year": y, "T": rec["T"], "pop": rec["pop"],
                     "L": rec["mean_L_adult"], "B": rec["mean_B"]})
    r = run(learning_schedule, seed, args.years, params=p, on_year=cb)
    return {"strength": strength, "kin": bool(kin), "learning_schedule": learning_schedule, "seed": seed, "T0": args.t0,
            "T_final": r["T_final"], "final_L": r["mean_L_adult"], "final_B": r["mean_B"],
            "final_S": r["mean_S"], "extinct": bool(r["extinct"]), "total_pop": r["total_pop"],
            "traj": traj}


def summarize(rows):
    live = [r for r in rows if not r["extinct"]]
    def med(key):
        v = [r[key] for r in live if r[key] == r[key]]
        return round(float(np.median(v)), 1) if v else None
    ext = sum(1 for r in rows if r["extinct"])
    return dict(medL=med("final_L"), medT=med("T_final"), medB=med("final_B"),
                ext=f"{ext}/{len(rows)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Recipient-routing and fecundity-benefit sweep.")
    ap.add_argument("--name", default="routing_benefit_sweep")
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0])
    ap.add_argument("--kins", type=int, nargs="+", default=[1, 0])   # 1=own-mother family route, 0=pooled
    ap.add_argument("--learning_schedules", nargs="+", default=["ordered", "shuffled"])
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=5000)
    ap.add_argument("--years", type=int, default=8000)
    ap.add_argument("--thin", type=int, default=100)
    ap.add_argument("--help-indep", type=float, default=3.0)
    ap.add_argument("--tvc", type=float, default=0.4)
    ap.add_argument("--founder-b", dest="founder_b", type=float, default=5.0)
    ap.add_argument("--l-founder-high", dest="l_founder_high", type=float, default=6.0)
    ap.add_argument("--n-demes", type=int, default=10)
    ap.add_argument("--n-initial", type=int, default=20)
    ap.add_argument("--k-deme", dest="k_deme", type=float, default=120.0)
    ap.add_argument("--t0", type=int, default=4)
    ap.add_argument("--max-states", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default=os.path.join(_REPO, "results", "raw"))
    args = ap.parse_args(argv)

    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    # strength 0 is help-off: kin flag irrelevant, run once (as kin=1) to avoid duplicate baselines
    jobs = []
    for st in args.strengths:
        kins = [1] if st == 0 else args.kins
        for kin in kins:
            for w in args.learning_schedules:
                for s in seeds:
                    jobs.append((st, kin, w, s, args))
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{args.name}.jsonl")
    print(f"[routing sweep] {len(jobs)} runs  years={args.years} help_indep={args.help_indep} "
          f"founder L<={args.l_founder_high}  workers={args.workers}", flush=True)

    results, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_worker, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result(); results.append(r)
            if len(results) % args.workers == 0 or len(results) == len(jobs):
                print(
                    f"[{int(time.time()-t0)}s] {len(results)}/{len(jobs)} "
                    f"(latest: str={r['strength']} kin={r['kin']} {r['learning_schedule'][:4]} "
                    f"s{r['seed']} L={round(r['final_L'],1) if r['final_L']==r['final_L'] else 'x'})",
                    flush=True,
                )
    results.sort(key=lambda r: (r["strength"], r["kin"], r["learning_schedule"], r["seed"]))
    with open(path, "w") as stream:
        for row in results:
            stream.write("RESULT_JSON:" + json.dumps(row) + "\n")

    cells = defaultdict(list)
    for r in results:
        mode = "off" if r["strength"] == 0 else ("kin" if r["kin"] else "diluted")
        cells[(r["learning_schedule"], mode, r["strength"])].append(r)
    for w in args.learning_schedules:
        print(f"\n=== ROUTING/BENEFIT SWEEP  learning_schedule={w}  (founder L<={args.l_founder_high}) ===")
        print(f"{'mode':>8} {'strength':>8} | {'medL':>5} {'medT':>5} {'medB':>5} {'extinct':>8}")
        for (ww, mode, st) in sorted(cells, key=lambda x: (x[1], x[2])):
            if ww != w:
                continue
            s = summarize(cells[(ww, mode, st)])
            print(f"{mode:>8} {st:>8} | {str(s['medL']):>5} {str(s['medT']):>5} {str(s['medB']):>5} {s['ext']:>8}")
    print(f"\n[routing sweep] wrote {len(results)} rows -> {path}")
    print("READ: baseline (off) L stays low. If own-mother help raises L above both "
          "baseline and pooled help, recipient routing supports a self-starting "
          "childhood-first response.")


if __name__ == "__main__":
    main()
