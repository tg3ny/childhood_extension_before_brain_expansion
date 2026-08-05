#!/usr/bin/env python3
"""Aggregate the included replicate-level records into a machine-readable summary."""
import json, os
import numpy as np
from collections import defaultdict
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(_REPO, "results", "raw")


def load(name):
    return [json.loads(l[l.find("{"):]) for l in open(os.path.join(RAW, name)) if l.startswith("RESULT_JSON:")]


def med(rr, key):
    v = [r[key] for r in rr if not r["extinct"] and r[key] == r[key]]
    return round(float(np.median(v)), 1) if v else None


def paired_effect(rows, pred_a, pred_b, key, bootstrap_seed, nd=2):
    a = {r["seed"]: r for r in rows if pred_a(r) and not r["extinct"]}
    b = {r["seed"]: r for r in rows if pred_b(r) and not r["extinct"]}
    seeds = sorted(set(a) & set(b))
    differences = np.asarray([a[seed][key] - b[seed][key] for seed in seeds], dtype=float)
    if differences.size == 0:
        return None
    rng = np.random.default_rng(bootstrap_seed)
    samples = rng.choice(differences, size=(20_000, differences.size), replace=True)
    boot = np.median(samples, axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "median": round(float(np.median(differences)), nd),
        "low": round(float(low), nd),
        "high": round(float(high), nd),
        "positive": int(np.sum(differences > 0)),
        "n": int(differences.size),
    }


out = {}

# --- juvenile-survival and learning-sequence controls (helpers off) + own-mother reference ---
ctrl = load("learning_sequence_control.jsonl")
haz = sorted({r["juv_hazard"] for r in ctrl}, reverse=True)
eco = []
for h in haz:
    row = {"survival": round(1 - h, 2)}
    for learning_schedule in ("ordered", "shuffled"):
        row[learning_schedule] = med([r for r in ctrl if not r["helped"] and r["learning_schedule"] == learning_schedule and abs(r["juv_hazard"] - h) < 1e-9], "final_L")
    eco.append(row)
kin_ref = med([r for r in ctrl if r["helped"] and abs(r["juv_hazard"] - 0.06) < 1e-9], "final_L")
out["learning_sequence_control"] = {"rows": eco, "kin_ref": kin_ref,
                  "n_per_cell": len({r["seed"] for r in ctrl if not r["helped"]})}

# --- mechanism: kin vs diluted vs off ---
fam = load("routing_benefit_sweep.jsonl")
strengths = sorted({r["strength"] for r in fam if r["strength"] > 0})
mech = []
offL = med([r for r in fam if r["learning_schedule"] == "ordered" and r["strength"] == 0], "final_L")
for s in strengths:
    kinrows = [r for r in fam if r["learning_schedule"] == "ordered" and r["strength"] == s and r["kin"]]
    dilrows = [r for r in fam if r["learning_schedule"] == "ordered" and r["strength"] == s and not r["kin"]]
    mech.append({"strength": s, "kin": med(kinrows, "final_L"), "diluted": med(dilrows, "final_L")})
out["mechanism"] = {"rows": mech, "off": offL,
                    "n_per_cell": len({r["seed"] for r in fam}),
                    "paired_focal": {
                        learning_schedule: paired_effect(
                            fam,
                            lambda r, w=learning_schedule: r["learning_schedule"] == w and r["strength"] == 4 and r["kin"],
                            lambda r, w=learning_schedule: r["learning_schedule"] == w and r["strength"] == 4 and not r["kin"],
                            "final_L",
                            20260727 + i,
                        )
                        for i, learning_schedule in enumerate(("ordered", "shuffled"))
                    }}

# --- knowledge-coupling sensitivity map ---
coupling_rows = load("knowledge_coupling_sweep.jsonl")
cells = defaultdict(list)
for r in coupling_rows:
    cells[(r["learning_schedule"], r["fec_knowledge_coef"], r["innov_mastery"])].append(r)
coup = []
for (w, fk, im) in sorted(cells):
    rr = cells[(w, fk, im)]
    ext = sum(1 for x in rr if x["extinct"])
    coup.append({"learning_schedule": w, "fec": fk, "imast": im, "L": med(rr, "final_L"),
                 "T": med(rr, "T_final"), "B": med(rr, "final_B"), "ext": f"{ext}/{len(rr)}"})
out["coupling"] = {
    "rows": coup,
    "n_per_cell": len({r["seed"] for r in coupling_rows}),
}


def load_opt(name):
    p = os.path.join(RAW, name)
    return load(name) if os.path.exists(p) else []


def med2(rr, key, nd=1):
    v = [r[key] for r in rr if not r.get("extinct") and r.get(key) == r.get(key)]
    return round(float(np.median(v)), nd) if v else None


# --- causal order by intervention (clamp) ---
clamp = load_opt("clamp_ordering.jsonl")
if clamp:
    arms = [("free", "None (free run)"), ("clamp_L_short", "Maturity held short"),
            ("clamp_L_long", "Maturity held long"), ("clamp_B_small", "Brain held small"),
            ("clamp_B_large", "Brain held large")]
    crows = []
    for a, lab in arms:
        rr = [r for r in clamp if r["arm"] == a]
        ext = sum(1 for r in rr if r["extinct"])
        crows.append({"arm": lab, "L": med2([r for r in rr], "L_adult"), "T": med2(rr, "T"),
                      "B": med2(rr, "B"), "n": f"{len(rr)-ext}/{len(rr)}"})
    out["clamp"] = {"rows": crows, "n_seeds": len({r["seed"] for r in clamp})}
    out["clamp"]["paired_checks"] = {
        "free_minus_short_T": paired_effect(
            clamp,
            lambda r: r["arm"] == "free",
            lambda r: r["arm"] == "clamp_L_short",
            "T",
            20260740,
            1,
        ),
        "smallB_minus_shortL_L": paired_effect(
            clamp,
            lambda r: r["arm"] == "clamp_B_small",
            lambda r: r["arm"] == "clamp_L_short",
            "L_adult",
            20260741,
            2,
        ),
    }

# --- kin-vs-pooled factorial + cost gradient ---
fac = load_opt("routing_channel_factorial.jsonl")
if fac:
    def fmed(pred, nd=2):
        v = [r["L"] for r in fac if pred(r) and not r["extinct"]]
        return round(float(np.median(v)), nd) if v else None
    twobytwo = []
    for kin in (True, False):
        for ch in ("fecundity", "survival"):
            twobytwo.append({"routing": "kin" if kin else "pooled", "channel": ch,
                             "L": fmed(lambda r, k=kin, c=ch: r["tag"] == "2x2" and r["kin"] == k and r["channel"] == c)})
    kf = fmed(lambda r: r["tag"] == "2x2" and r["kin"] and r["channel"] == "fecundity")
    pf = fmed(lambda r: r["tag"] == "2x2" and (not r["kin"]) and r["channel"] == "fecundity")
    costg = [{"cost": c, "L": fmed(lambda r, cc=c: r["tag"] == "cost" and abs(r["cost"] - cc) < 1e-9)}
             for c in (0.0, 0.02, 0.05, 0.1, 0.2)]
    routing = []
    for benefit in (0.0, 2.0, 4.0, 6.0):
        for kin in ((True,) if benefit == 0 else (True, False)):
            rr = [r for r in fac if r["tag"] == "routing" and r["benefit"] == benefit and r["kin"] == kin]
            routing.append({"benefit": benefit, "routing": "kin" if kin else "pooled",
                            "L": med2(rr, "L", 2)})
    dose = []
    for kin in (True, False):
        rr = [r for r in fac if r["tag"] == "2x2" and r["kin"] == kin and r["channel"] == "fecundity"]
        dose.append({
            "routing": "kin" if kin else "pooled",
            "production": med2(rr, "production_per_year", 2),
            "maternal_help": med2(rr, "maternal_help_per_mother_year", 4),
            "expected_birth_gain": med2(rr, "expected_birth_gain_per_mother_year", 4),
            "birth_rate": med2(rr, "births_per_mother_year", 4),
        })
    out["factorial"] = {"rows": twobytwo, "routing_effect": (round(kf - pf, 2) if (kf and pf) else None),
                        "paired_routing_effect": paired_effect(
                            fac,
                            lambda r: r["tag"] == "2x2" and r["kin"] and r["channel"] == "fecundity",
                            lambda r: r["tag"] == "2x2" and (not r["kin"]) and r["channel"] == "fecundity",
                            "L",
                            20260750,
                        ),
                        "cost_gradient": costg, "routing_sweep": routing, "dose": dose,
                        "n_seeds": len({r["seed"] for r in fac})}

# --- benefit x cost map (both engines) ---
def cost_map(name, benefits):
    rows = load_opt(name)
    if not rows:
        return None
    costs = sorted({r["cost"] for r in rows})
    grid = []
    for b in benefits:
        vals = []
        for c in costs:
            v = [r["L"] for r in rows if abs(r["benefit"] - b) < 1e-9 and abs(r["cost"] - c) < 1e-9 and not r["extinct"]]
            vals.append(round(float(np.median(v)), 1) if v else None)
        grid.append({"benefit": b, "vals": vals})
    return {
        "costs": [str(c) for c in costs],
        "grid": grid,
        "n_per_cell": len({r["seed"] for r in rows}),
    }
out["map_saturating"] = cost_map("cost_benefit_map_saturating.jsonl", [2.0, 3.0, 4.0, 6.0])
out["map_compounding"] = cost_map("cost_benefit_map_compounding.jsonl", [2.0, 3.0, 4.0, 6.0])

# --- robustness: inheritance mixing and helper-duration cap ---
rob = load_opt("robustness_controls.jsonl")
if rob:
    robustness = {}
    for control in ("inheritance", "helper_cap"):
        rows = []
        vals = sorted({r["value"] for r in rob if r["control"] == control}, reverse=(control == "inheritance"))
        for value in vals:
            rr = [r for r in rob if r["control"] == control and r["value"] == value]
            rows.append({"value": value, "L": med2(rr, "L"), "T": med2(rr, "T"), "B": med2(rr, "B"),
                         "n": len(rr) - sum(r["extinct"] for r in rr)})
        robustness[control] = rows
    robustness["n_seeds"] = len({r["seed"] for r in rob})
    out["robustness"] = robustness

# --- decoupled inheritance: separate weights for B, L, and S ---
dec = load_opt("decoupled_inheritance.jsonl")
if dec:
    labels = {
        "all_maternal": "all maternal-only",
        "all_mixed": "all mixed",
        "L_maternal_only": "L maternal-only",
        "B_maternal_only": "B maternal-only",
    }
    dec_rows = []
    for learning_schedule in ("ordered", "shuffled"):
        for mode in ("all_maternal", "all_mixed", "L_maternal_only", "B_maternal_only"):
            rr = [r for r in dec if r["learning_schedule"] == learning_schedule and r["mode"] == mode]
            exemplar = rr[0]
            dec_rows.append({
                "learning_schedule": learning_schedule,
                "mode": labels[mode],
                "weights": f"{exemplar['maternal_weight_B']:.1f}/{exemplar['maternal_weight_L']:.1f}/{exemplar['maternal_weight_S']:.1f}",
                "L": med2(rr, "L", 1),
                "T": med2(rr, "T", 1),
                "B": med2(rr, "B", 1),
                "n": len(rr) - sum(r["extinct"] for r in rr),
            })
    out["decoupled_inheritance"] = {
        "rows": dec_rows,
        "n_seeds": len({r["seed"] for r in dec}),
    }

# --- matched 4,000/8,000/12,000-model-year convergence analysis ---
conv = load_opt("run_length_convergence.jsonl")
if conv:
    conv_rows = []
    for schedule_i, learning_schedule in enumerate(("ordered", "shuffled")):
        for horizon_i, horizon in enumerate((4000, 8000, 12000)):
            cell = [
                r
                for r in conv
                if r["learning_schedule"] == learning_schedule and r["horizon_years"] == horizon
            ]
            routes = {
                route: [r for r in cell if r["route"] == route]
                for route in ("off", "pooled", "own-mother")
            }
            effect = paired_effect(
                cell,
                lambda r: r["route"] == "own-mother",
                lambda r: r["route"] == "pooled",
                "L",
                20260727 + 100 * schedule_i + horizon_i,
            )
            conv_rows.append({
                "learning_schedule": learning_schedule,
                "horizon": horizon,
                "off_L": med2(routes["off"], "L", 2),
                "pooled_L": med2(routes["pooled"], "L", 2),
                "own_L": med2(routes["own-mother"], "L", 2),
                "effect": effect,
                "own_B": med2(routes["own-mother"], "B", 2),
                "own_T": med2(routes["own-mother"], "T", 1),
                "own_maternal_age": med2(
                    routes["own-mother"], "mean_maternal_age_at_birth", 2
                ),
                "own_generation_equivalents": med2(
                    routes["own-mother"],
                    "maternal_generation_count_equivalent",
                    1,
                ),
                "off_generation_equivalents": med2(
                    routes["off"],
                    "maternal_generation_count_equivalent",
                    1,
                ),
            })
    out["convergence"] = {
        "rows": conv_rows,
        "n_seeds": len({r["seed"] for r in conv}),
    }

output_path = os.path.join(_REPO, "results", "summary.json")
with open(output_path, "w") as f:
    json.dump(out, f, indent=1)
print(f"wrote {output_path}")
print(json.dumps(out, indent=1)[:1500])
