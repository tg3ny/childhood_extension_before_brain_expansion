#!/usr/bin/env python3
"""Compare parameter dependence under saturating and compounding fecundity returns."""
import json, os, sys
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_REPO, ".matplotlib-cache"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "pdf.fonttype": 42, "ps.fonttype": 42})

def load(name):
    rows = [json.loads(l[l.find("{"):]) for l in open(os.path.join(_REPO, "results", "raw", name)) if l.startswith("RESULT_JSON:")]
    return rows
def grid(rows, benefits, costs):
    g = np.full((len(benefits), len(costs)), np.nan)
    for i, b in enumerate(benefits):
        for j, c in enumerate(costs):
            v = [r["L"] for r in rows if abs(r["benefit"]-b)<1e-9 and abs(r["cost"]-c)<1e-9 and not r["extinct"]]
            if v: g[i, j] = np.median(v)
    return g

saturating = load("cost_benefit_map_saturating.jsonl")
compounding = load("cost_benefit_map_compounding.jsonl")
costs = [0.0, 0.02, 0.05, 0.1]
benefits = [2.0, 3.0, 4.0, 6.0]
gs = grid(saturating, benefits, costs); gc = grid(compounding, benefits, costs)

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
for panel, ax, g, bens, ttl in [("A", axes[0], gs, benefits, "Saturating fecundity return"),
                                ("B", axes[1], gc, benefits, "Compounding fecundity return")]:
    im = ax.imshow(g, cmap="YlGnBu", aspect="auto", origin="lower", vmin=2.5, vmax=8)
    ax.set_xticks(range(len(costs))); ax.set_xticklabels(costs)
    ax.set_yticks(range(len(bens))); ax.set_yticklabels([f"{int(b)}×" for b in bens])
    ax.set_xlabel("helper cost"); ax.set_ylabel("fecundity benefit of help")
    ax.set_title(ttl, fontsize=9.5)
    ax.text(-0.12, 1.03, panel, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="bottom", ha="left")
    for i in range(len(bens)):
        for j in range(len(costs)):
            if not np.isnan(g[i, j]):
                ax.text(j, i, f"{g[i,j]:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if g[i, j] > 5.5 else "#333333")
cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02); cb.set_label("evolved childhood $L$", fontsize=8)
os.makedirs(os.path.join(_REPO, "figures"), exist_ok=True)
stem = os.path.join(_REPO, "figures", "cost_benefit_map")
for ext in ("png", "pdf"):
    out = f"{stem}.{ext}"
    fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight", facecolor="white")
    print("wrote", out)
plt.close(fig)
