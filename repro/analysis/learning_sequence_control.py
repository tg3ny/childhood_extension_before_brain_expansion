#!/usr/bin/env python3
"""Learning-sequence control with helpers off.

The ``learning_schedule`` manipulation changes the sequence in which learning states are
encountered; it is not a model of resource scarcity or seasonality.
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

BASE = dict(T0=4, L_founder_high=6.0, knowledge_return_absolute=True, tech_value_coef=1.0,
            beta=5e-5, lam=0.5, fec_knowledge_coef=0.06, innov_mastery=0.7)
HAZ = [0.08, 0.06, 0.04, 0.02, 0.01]
LEARNING_SCHEDULES = ["ordered", "shuffled"]
SEEDS = list(range(7000, 7030))


def worker(job):
    jh, learning_schedule, helped, seed = job
    hc = 6.0 if helped else 0.0
    p = ModelParameters(**BASE, juv_hazard=jh, help_coef=0.0, help_fec_coef=hc, help_kin=True,
                  help_cost_coef=(0.02 if helped else 0.0))
    r = run(learning_schedule, seed, 8000, params=p)
    return {"juv_hazard": jh, "learning_schedule": learning_schedule, "helped": helped, "seed": seed,
            "final_L": r["mean_L_adult"], "T_final": r["T_final"], "final_B": r["mean_B"],
            "extinct": bool(r["extinct"])}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--seed-start", type=int, default=7000)
    args = parser.parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    jobs = [(jh, w, False, s) for jh in HAZ for w in LEARNING_SCHEDULES for s in seeds]
    jobs += [(0.06, w, True, s) for w in LEARNING_SCHEDULES for s in seeds]
    out = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results", "raw", "learning_sequence_control.jsonl",
    )
    t0 = time.time(); done = 0; rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(worker, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result(); done += 1
            rows.append(r)
            if done % args.workers == 0 or done == len(jobs):
                print(
                    f"[{int(time.time()-t0)}s] {done}/{len(jobs)} "
                    f"(latest: jh={r['juv_hazard']} {r['learning_schedule'][:4]} "
                    f"help={r['helped']} s{r['seed']})",
                    flush=True,
                )
    rows.sort(key=lambda r: (r["helped"], r["juv_hazard"], r["learning_schedule"], r["seed"]))
    with open(out, "w") as stream:
        for row in rows:
            stream.write("RESULT_JSON:" + json.dumps(row) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
