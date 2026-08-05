#!/usr/bin/env python3
"""Joint outcomes across knowledge return and technology-ratchet thresholds.

This supplementary sensitivity sweep records final adult L and B together with the
technology frontier T. It is descriptive; causal-order claims are based on the
trait-clamp interventions in clamp_ordering.py.

    python3 analysis/knowledge_coupling_sweep.py --years 8000 --seeds 30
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
    fk, imast, learning_schedule, seed, args = job
    p = ModelParameters(
        n_demes=args.n_demes, n_initial=args.n_initial, K_deme=args.k_deme,
        founder_B=args.founder_b, L_founder_high=args.l_founder_high,
        T0=args.t0, max_states=args.max_states,
        knowledge_return_absolute=True, tech_value_coef=args.tvc, beta=args.beta, lam=args.lam,
        fec_knowledge_coef=fk, innov_mastery=imast,
        help_indep=args.help_indep, help_coef=0.0, help_fec_coef=args.help_strength, help_kin=True,
        help_prod_saturate=True, compounding_fecundity_return=True, help_cost_coef=0.02,
    )
    r = run(learning_schedule, seed, args.years, params=p)
    return {"fec_knowledge_coef": fk, "innov_mastery": imast, "learning_schedule": learning_schedule, "seed": seed, "T0": args.t0,
            "T_final": r["T_final"], "final_L": r["mean_L_adult"], "final_B": r["mean_B"],
            "final_S": r["mean_S"], "extinct": bool(r["extinct"]), "total_pop": r["total_pop"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="knowledge_coupling_sweep")
    ap.add_argument("--fec-coefs", dest="fec_coefs", type=float, nargs="+", default=[0.02, 0.06, 0.12])
    ap.add_argument("--innov-masteries", dest="innov_masteries", type=float, nargs="+", default=[0.9, 0.7])
    ap.add_argument("--learning_schedules", nargs="+", default=["ordered", "shuffled"])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed-start", type=int, default=6000)
    ap.add_argument("--years", type=int, default=8000)
    ap.add_argument("--help-strength", dest="help_strength", type=float, default=6.0)
    ap.add_argument("--help-indep", type=float, default=3.0)
    ap.add_argument("--tvc", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=5e-5)
    ap.add_argument("--lam", type=float, default=0.5)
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
    jobs = [(fk, im, w, s, args) for fk in args.fec_coefs for im in args.innov_masteries
            for w in args.learning_schedules for s in seeds]
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{args.name}.jsonl")
    print(f"[coupling sweep] {len(jobs)} runs  years={args.years} help={args.help_strength} "
          f"workers={args.workers}", flush=True)
    results, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_worker, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result(); results.append(r)
            if len(results) % args.workers == 0 or len(results) == len(jobs):
                print(
                    f"[{int(time.time()-t0)}s] {len(results)}/{len(jobs)} "
                    f"(latest: fk={r['fec_knowledge_coef']} imast={r['innov_mastery']} "
                    f"{r['learning_schedule'][:4]} s{r['seed']} L="
                    f"{round(r['final_L'],1) if r['final_L']==r['final_L'] else 'x'})",
                    flush=True,
                )
    results.sort(key=lambda r: (r["fec_knowledge_coef"], r["innov_mastery"], r["learning_schedule"], r["seed"]))
    with open(path, "w") as stream:
        for row in results:
            stream.write("RESULT_JSON:" + json.dumps(row) + "\n")

    cells = defaultdict(list)
    for r in results:
        cells[(r["learning_schedule"], r["fec_knowledge_coef"], r["innov_mastery"])].append(r)
    for w in args.learning_schedules:
        print(f"\n=== KNOWLEDGE COUPLING MAP  learning_schedule={w}  (median final L / T / B) ===")
        print(f"{'fecK':>6} {'imast':>6} | {'medL':>5} {'medT':>5} {'medB':>5} {'extinct':>8}")
        for (ww, fk, im) in sorted(cells):
            if ww != w:
                continue
            rr = cells[(ww, fk, im)]; live = [x for x in rr if not x["extinct"]]
            def med(key):
                v=[x[key] for x in live if x[key]==x[key]]; return round(float(np.median(v)),1) if v else None
            ext = sum(1 for x in rr if x["extinct"])
            print(f"{fk:>6} {im:>6} | {str(med('final_L')):>5} {str(med('T_final')):>5} "
                  f"{str(med('final_B')):>5} {str(ext)+'/'+str(len(rr)):>8}")
    print(f"\n[coupling sweep] wrote {len(results)} rows -> {path}")


if __name__ == "__main__":
    main()
