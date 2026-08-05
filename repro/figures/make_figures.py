#!/usr/bin/env python3
"""Generate the main figures for the childhood-first model.

Fig 1 — conceptual: hypothesis contrast, non-circular design, juvenile-helper learning-window loop.
Fig 2 — routing and benefit dependence of delayed maturity.
Fig 3 — trait-clamp interventions and mechanism robustness.

Okabe-Ito colorblind-safe palette; single-axis panels; thin marks; recessive grids.
"""
import json, os, sys
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_REPO, ".matplotlib-cache"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

RAW = os.path.join(_REPO, "results", "raw")
FIGS = os.path.join(_REPO, "figures")
os.makedirs(FIGS, exist_ok=True)

# ---- Okabe-Ito palette (colorblind-safe) ----
C_L = "#D55E00"   # childhood (vermillion)
C_T = "#009E73"   # technology (bluish green)
C_B = "#0072B2"   # brain (blue)
C_KIN = "#009E73"
C_DIL = "#E69F00" # diluted help (orange)
C_OFF = "#8A8A8A" # no help / baseline (neutral grey)
C_ACC = "#CC79A7" # accent (reddish purple)
INK = "#222222"; MUTED = "#666666"; GRID = "#DDDDDD"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "axes.edgecolor": "#777777", "axes.linewidth": 0.9,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.labelcolor": INK,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 320, "savefig.dpi": 320,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def load(name, **filt):
    rows = []
    with open(os.path.join(RAW, name)) as fh:
        for line in fh:
            if not line.startswith("RESULT_JSON:"):
                continue
            r = json.loads(line[len("RESULT_JSON:"):])
            if all(abs(r.get(k, -999) - v) < 1e-9 if isinstance(v, (int, float)) else r.get(k) == v
                   for k, v in filt.items()):
                rows.append(r)
    return rows


def panel_label(ax, s, dx=-0.16, dy=1.06):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="left")


def med(rr, key):
    v = [r[key] for r in rr if not r["extinct"] and r[key] == r[key]]
    return float(np.median(v)) if v else np.nan


def save_figure(fig, stem):
    """Write a review PNG and a publication-ready vector PDF."""
    png = os.path.join(FIGS, f"{stem}.png")
    pdf = os.path.join(FIGS, f"{stem}.pdf")
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", png)
    print("wrote", pdf)


# ===========================================================================
def fig3():
    clamp = load("clamp_ordering.jsonl")
    robust = load("robustness_controls.jsonl")

    def values(rows, pred, key):
        return np.array([r[key] for r in rows if pred(r) and not r["extinct"] and r[key] == r[key]], float)

    def cmed(arm, key):
        vals = values(clamp, lambda r: r["arm"] == arm, key)
        return float(np.median(vals)) if len(vals) else np.nan

    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.85))

    ax = axes[0]
    labs = ["held\nshort", "free", "held\nlong"]
    arms = ["clamp_L_short", "free", "clamp_L_long"]
    medians = [cmed(arm, "T") for arm in arms]
    ax.bar(labs, medians, color=[C_L, C_OFF, C_L], width=0.62, zorder=2)
    for i, arm in enumerate(arms):
        vals = values(clamp, lambda r, a=arm: r["arm"] == a, "T")
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.13, 0.13, len(vals)), vals,
                   s=7, color=INK, alpha=0.45, zorder=3)
    ax.axhline(4, color=MUTED, ls=":", lw=0.9)
    ax.set_ylabel("technology reached ($T$)")
    ax.set_xlabel("age-at-maturity clamp")
    ax.set_title("Short maturity blocks\nthe take-off", fontsize=8.8, pad=6)
    ax.grid(axis="x", visible=False)
    panel_label(ax, "A", dx=-0.22)

    ax = axes[1]
    labs = ["held\nsmall", "free", "held\nlarge"]
    arms = ["clamp_B_small", "free", "clamp_B_large"]
    medians = [cmed(arm, "L_adult") for arm in arms]
    annotation_y = max(medians) + 0.9
    ax.bar(labs, medians, color=[C_B, C_OFF, C_B], width=0.62, zorder=2)
    for i, arm in enumerate(arms):
        vals = values(clamp, lambda r, a=arm: r["arm"] == a, "L_adult")
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.13, 0.13, len(vals)), vals,
                   s=7, color=INK, alpha=0.45, zorder=3)
        ax.text(i, annotation_y, f"$T$={cmed(arm, 'T'):.0f}", ha="center", va="center",
                fontsize=7, color=MUTED)
    ax.set_ylabel("evolved age at maturity $L$")
    ax.set_xlabel("brain-size clamp")
    ax.set_title("Delayed maturity does not\nrequire brain growth", fontsize=8.8, pad=6)
    ax.set_ylim(0, max(medians) + 1.55)
    ax.grid(axis="x", visible=False)
    panel_label(ax, "B", dx=-0.22)

    ax = axes[2]
    weights = [1.0, 0.75, 0.5, 0.25]
    groups = [values(
        robust, lambda r, w=w: r["control"] == "inheritance" and r["value"] == w, "L")
        for w in weights]
    medians = [float(np.median(v)) for v in groups]
    q25 = [float(np.percentile(v, 25)) for v in groups]
    q75 = [float(np.percentile(v, 75)) for v in groups]
    ax.errorbar(weights, medians,
                yerr=[np.array(medians) - np.array(q25), np.array(q75) - np.array(medians)],
                fmt="o-", color=C_ACC, lw=2, ms=4, capsize=2)
    ax.axhline(2.5, color=C_OFF, ls=":", lw=1)
    ax.set_xlabel("maternal transmission weight")
    ax.set_ylabel("evolved age at maturity $L$")
    ax.set_title("Shared-trait transmission\ncontrol", fontsize=8.8, pad=6)
    ax.set_xlim(1.05, 0)
    ax.set_xticks([1.0, 0.75, 0.5, 0.25, 0], ["1.0", "0.75", "0.5", "0.25", "0"])
    ax.set_ylim(0, 8.4)
    panel_label(ax, "C", dx=-0.30, dy=1.06)

    ax = axes[3]
    caps = [2.0, 4.0, 6.0, -1.0]
    groups = [values(
        robust, lambda r, c=c: r["control"] == "helper_cap" and r["value"] == c, "L")
        for c in caps]
    medians = [float(np.median(v)) for v in groups]
    q25 = [float(np.percentile(v, 25)) for v in groups]
    q75 = [float(np.percentile(v, 75)) for v in groups]
    positions = np.arange(len(caps))
    ax.errorbar(positions, medians,
                yerr=[np.array(medians) - np.array(q25), np.array(q75) - np.array(medians)],
                fmt="o-", color=C_KIN, lw=2, ms=4, capsize=2)
    ax.axhline(2.5, color=C_OFF, ls=":", lw=1)
    ax.set_xticks(positions, ["2", "4", "6", "none"])
    ax.set_xlabel("maximum helper-years")
    ax.set_ylabel("evolved age at maturity $L$")
    ax.set_title("Finite helper-window\ncontrol", fontsize=8.8, pad=6)
    ax.set_ylim(0, 8.4)
    panel_label(ax, "D", dx=-0.30, dy=1.06)

    fig.tight_layout(w_pad=1.8, rect=(0, 0, 1, 0.98))
    save_figure(fig, "figure3_interventions")


# ===========================================================================
def fig2():
    # A: juvenile-survival and learning-sequence controls with helpers off
    ctrl = load("learning_sequence_control.jsonl")
    survivals = sorted({1.0 - r["juv_hazard"] for r in ctrl})
    positions = np.arange(len(survivals))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axes[0]
    for learning_schedule, col, mk, lab in [("ordered", C_OFF, "o", "ordered learning"),
                                ("shuffled", C_B, "s", "shuffled learning")]:
        groups = [[r["final_L"] for r in ctrl if not r["helped"] and r["learning_schedule"] == learning_schedule
                   and abs((1.0 - r["juv_hazard"]) - s) < 1e-9 and not r["extinct"]]
                  for s in survivals]
        ys = [np.median(v) for v in groups]
        ax.plot(positions, ys, mk + "-", color=col, lw=2, ms=5, label=f"no help ({lab})")
        ax.fill_between(positions, [np.percentile(v, 25) for v in groups],
                        [np.percentile(v, 75) for v in groups], color=col, alpha=0.12)
    kin = med([r for r in ctrl if r["helped"] and abs(r["juv_hazard"] - 0.06) < 1e-9], "final_L")
    ax.axhline(kin, color=C_KIN, lw=1.8, ls="--", label="with own-mother help")
    ax.set_xticks(positions, [f"{s:.2f}" for s in survivals])
    ax.set_xlabel("juvenile survival setting (per year)"); ax.set_ylabel("evolved age at maturity $L$")
    ax.set_title("Help-off controls", fontsize=10)
    ax.set_ylim(0, 8.2)
    ax.legend(frameon=False, loc="upper left", handlelength=1.6, fontsize=7.5)
    panel_label(ax, "A")

    # B: mechanism control — final L vs helper strength for own-mother vs pooled vs off
    fam = load("routing_benefit_sweep.jsonl")
    strengths = sorted({r["strength"] for r in fam})
    ax = axes[1]
    for kinflag, col, lab, mk in [(True, C_KIN, "own-mother route", "o"), (False, C_DIL, "pooled route", "s")]:
        xs = [s for s in strengths if s > 0]
        groups = [[r["final_L"] for r in fam if r["learning_schedule"] == "ordered" and r["strength"] == s
                   and r["kin"] == kinflag and not r["extinct"]] for s in xs]
        ys = [np.median(v) for v in groups]
        ax.plot(xs, ys, mk + "-", color=col, lw=2, ms=5, label=lab)
        ax.fill_between(xs, [np.percentile(v, 25) for v in groups],
                        [np.percentile(v, 75) for v in groups], color=col, alpha=0.12)
    offL = med([r for r in fam if r["learning_schedule"] == "ordered" and r["strength"] == 0], "final_L")
    ax.axhline(offL, color=C_OFF, lw=1.5, ls=":", label="no help")
    ax.set_xlabel("fecundity-benefit coefficient"); ax.set_ylabel("evolved age at maturity $L$")
    ax.set_title("Routing changes the outcome", fontsize=10)
    ax.set_xlim(0, 4.2)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_ylim(0, 7.7)
    ax.legend(frameon=False, loc="upper left", handlelength=1.6, fontsize=7.5)
    panel_label(ax, "B")

    # C: self-start trajectory contrast — own-mother help vs no-help L over time
    ax = axes[2]
    def traj_L(rr):
        return [(np.array([e["year"]/1000 for e in r["traj"]]), np.array([e["L"] for e in r["traj"]])) for r in rr]
    kin_rows = [r for r in fam if r["learning_schedule"] == "ordered" and r["kin"] and r["strength"] == 4.0 and not r["extinct"]]
    off_rows = [r for r in fam if r["learning_schedule"] == "ordered" and r["strength"] == 0.0 and not r["extinct"]]
    for rows, color, label in [
        (kin_rows, C_KIN, "own-mother help"),
        (off_rows, C_OFF, "no help"),
    ]:
        trajectories = traj_L(rows)
        x = trajectories[0][0]
        y = np.vstack([values for _, values in trajectories])
        ax.fill_between(
            x,
            np.percentile(y, 25, axis=0),
            np.percentile(y, 75, axis=0),
            color=color,
            alpha=0.16,
            linewidth=0,
        )
        ax.plot(x, np.median(y, axis=0), color=color, lw=2, label=label)
    ax.set_xlabel("time (thousand model-years)"); ax.set_ylabel("age at maturity $L$")
    ax.set_title("Delayed maturity evolves", fontsize=10)
    ax.set_ylim(0, 7.7)
    ax.legend(frameon=False, loc="center right", handlelength=1.6)
    panel_label(ax, "C")

    fig.tight_layout(w_pad=1.6)
    save_figure(fig, "figure2_routing_results")


# ===========================================================================
def _box(ax, xy, w, h, text, fc, ec=None, fs=8, tc=INK, bold=False):
    ec = ec or fc
    b = FancyBboxPatch((xy[0]-w/2, xy[1]-h/2), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       linewidth=1.3, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(b)
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight=("bold" if bold else "normal"), zorder=3)


def _arrow(ax, a, b, color=INK, style="-|>", lw=1.6, rad=0.0, dashed=False, shrink=16):
    ar = FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, lw=lw,
                         color=color, connectionstyle=f"arc3,rad={rad}",
                         linestyle=("--" if dashed else "-"), shrinkA=shrink, shrinkB=shrink, zorder=1)
    ax.add_patch(ar)


def fig1():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    tan = "#F2E9DE"; lgrey = "#ECECEC"
    # A: hypothesis contrast
    ax = axes[0]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.96, "Two orderings", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(0.02, 0.80, "Brain-first (standard)", fontsize=7.5, color=MUTED)
    _box(ax, (0.22, 0.66), 0.28, 0.11, "big brain", C_B, tc="white", fs=7, bold=True)
    _box(ax, (0.73, 0.66), 0.44, 0.11, "delayed maturity", C_L, tc="white", fs=7, bold=True)
    _arrow(ax, (0.375, 0.66), (0.52, 0.66), color=MUTED, shrink=2)
    ax.text(0.02, 0.42, "Childhood-first (tested here)", fontsize=7.5, color=MUTED)
    _box(ax, (0.28, 0.28), 0.44, 0.11, "delayed maturity", C_L, tc="white", fs=7, bold=True)
    _box(ax, (0.80, 0.28), 0.28, 0.11, "big brain", C_B, tc="white", fs=7, bold=True)
    _arrow(ax, (0.51, 0.28), (0.665, 0.28), color=INK, shrink=2)
    ax.text(0.5, 0.09, "which trait shifted first?", ha="center", fontsize=7.2, style="italic", color=MUTED)
    panel_label(ax, "A", dx=-0.04, dy=1.10)

    # B: non-circular design
    ax = axes[1]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.96, "Non-circular design", ha="center", fontsize=9.5, fontweight="bold")
    _box(ax, (0.25, 0.72), 0.30, 0.12, "cooperative\ncare / help", C_ACC, tc="white", fs=7, bold=True)
    _box(ax, (0.75, 0.72), 0.30, 0.12, "survival &\nreproduction", lgrey, ec="#BBBBBB", fs=7)
    _arrow(ax, (0.40, 0.72), (0.60, 0.72), color=INK, shrink=2)
    ax.text(0.5, 0.60, "permitted", ha="center", fontsize=7, color=INK)
    # forbidden
    _box(ax, (0.23, 0.34), 0.30, 0.12, "care / help", C_ACC, tc="white", fs=7, bold=True)
    _box(ax, (0.77, 0.34), 0.34, 0.12, "brain, maturity,\nskills", "#F5D9D2", ec=C_L, fs=7)
    _arrow(ax, (0.38, 0.34), (0.60, 0.34), color=C_L, dashed=True, shrink=2)
    ax.add_patch(Circle((0.49, 0.34), 0.036, facecolor="white", edgecolor=C_L, lw=2.0, zorder=5))
    ax.plot([0.468, 0.512], [0.315, 0.365], color=C_L, lw=2.0, zorder=6, solid_capstyle="round")
    ax.text(0.5, 0.19, "forbidden — verified", ha="center", fontsize=7, color=C_L)
    ax.text(0.5, 0.06, "any effect must emerge from\nwho survives & reproduces", ha="center",
            fontsize=7, style="italic", color=MUTED)
    panel_label(ax, "B", dx=-0.04, dy=1.10)

    # C: juvenile-helper learning-window loop
    ax = axes[2]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.96, "Juvenile-helper loop", ha="center", fontsize=9.5, fontweight="bold")
    _box(ax, (0.5, 0.80), 0.46, 0.11, "later maturity $L$", C_L, tc="white", fs=7, bold=True)
    _box(ax, (0.24, 0.52), 0.40, 0.12, "older juvenile\nhelps mother", C_ACC, tc="white", fs=7, bold=True)
    _box(ax, (0.77, 0.52), 0.38, 0.12, "learning\nwindow", "#CDE7DE", ec=C_T, fs=7)
    _box(ax, (0.5, 0.22), 0.56, 0.11, "skills and bigger brain", C_T, tc="white", fs=7, bold=True)
    _arrow(ax, (0.40, 0.76), (0.28, 0.585), color=INK, rad=-0.2, shrink=6)
    _arrow(ax, (0.24, 0.465), (0.40, 0.30), color=INK, rad=-0.2, shrink=6, style="-|>")
    ax.text(0.13, 0.36, "maternal\nfecundity", fontsize=6.5, color=MUTED,
            ha="center", va="center")
    _arrow(ax, (0.60, 0.76), (0.74, 0.585), color=INK, rad=0.2, shrink=6)
    _arrow(ax, (0.77, 0.465), (0.60, 0.30), color=INK, rad=0.2, shrink=6)
    _arrow(ax, (0.40, 0.26), (0.42, 0.745), color=C_L, rad=0.42, shrink=6, dashed=True, lw=1.3)
    ax.text(0.5, 0.05, "family feedback; maturity can evolve first", ha="center", fontsize=7,
            style="italic", color=MUTED)
    panel_label(ax, "C", dx=-0.04, dy=1.10)

    fig.tight_layout(w_pad=1.0)
    save_figure(fig, "figure1_model_design")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "1"):
        fig1()
    if which in ("all", "2"):
        fig2()
    if which in ("all", "3"):
        fig3()
