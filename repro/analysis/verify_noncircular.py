#!/usr/bin/env python3
"""Verify determinism and the forbidden-edge design of the canonical model."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from childhood_first.model import ModelParameters, run

BASE = dict(T0=4, tech_value_coef=0.4, knowledge_return_absolute=True)
ok = True


def check(name, condition, detail=""):
    global ok
    ok = ok and condition
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")


def recorded(**kwargs):
    trajectory = []

    def capture(year, rec):
        if year % 25 == 0:
            trajectory.append((
                year, rec["T"], rec["pop"], rec["n_adult"],
                rec["mean_L"], rec["mean_L_adult"], rec["mean_B"], rec["mean_S"],
            ))

    result = run("ordered", 11, 1500, params=ModelParameters(**BASE, **kwargs), on_year=capture)
    return trajectory, result


print("Verification - canonical model (childhood_first/model.py)\n")

# Determinism is checked on full recorded B/L/S/T/population trajectories.
ta, a = recorded(help_fec_coef=6.0, help_kin=True, help_cost_coef=0.02)
tb, b = recorded(help_fec_coef=6.0, help_kin=True, help_cost_coef=0.02)
check("determinism across full recorded trajectories", ta == tb and a == b)

# With both help channels at zero, changing every routing/production/cost
# parameter must leave full trait and population trajectories unchanged.
t0, r0 = recorded(help_coef=0.0, help_fec_coef=0.0)
t1, r1 = recorded(
    help_coef=0.0, help_fec_coef=0.0, help_kin=False,
    help_fec_pooled=True, help_indep=8.0, help_prod_coef=9.0,
    help_prod_saturate=False, help_prod_tau=0.2, compounding_fecundity_return=False,
    help_cost_coef=0.4, helper_duration_cap=1.0,
)
check("help-off neutrality across full recorded trajectories", t0 == t1 and r0 == r1)

# Turning off the technology ratchet must freeze T regardless of innovation settings.
c = run("ordered", 11, 800, params=ModelParameters(**BASE, tech_growth=False, innov_mastery=0.9))
d = run("ordered", 11, 800, params=ModelParameters(
    **BASE, tech_growth=False, innov_mastery=0.3, mastery_skill=0.9))
check("technology-growth switch freezes the frontier", c["T_final"] == BASE["T0"])
check("frozen frontier is independent of innovation parameters",
      c["T_hist"] == d["T_hist"] and c["mean_L"] == d["mean_L"] and c["mean_B"] == d["mean_B"])

# Sanity check on the low-cost fecundity mechanism.
no_help = run("ordered", 11, 6000, params=ModelParameters(**BASE))
kin = run("ordered", 11, 6000, params=ModelParameters(
    **BASE, help_coef=0.0, help_fec_coef=6.0, help_kin=True, help_cost_coef=0.02))
check("kin-routed fecundity help lengthens the juvenile period",
      kin["mean_L"] > no_help["mean_L"] + 2.0,
      f"no-help L={no_help['mean_L']:.1f}; kin L={kin['mean_L']:.1f}")

print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}")
sys.exit(0 if ok else 1)
