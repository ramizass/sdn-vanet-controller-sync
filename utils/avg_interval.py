# utils/avg_interval.py
#
# IEEE-quality average sync interval chart.
# Shows the mean synchronization interval (tau) selected by each method
# in each traffic scenario, derived from the sync_interval column in the
# per-run CSVs (available for all 4 methods).
#
# This directly reveals each method's adaptation behaviour:
#   Static  -> fixed tau regardless of scenario
#   XGBoost -> learned offline; may or may not adapt with density
#   DQN     -> tau ~ 10 across all scenarios (overestimation bias)
#   DDQN    -> tau ~ 15 across all scenarios (correct optimum)
#   CR-DDQN -> tau shifts with the risk_lambda operating point (proposed)
#
# Outputs:
#   results/avg_interval.png          -- grouped bars per scenario
#   results/avg_interval_heatmap.png  -- heatmap: method x scenario

import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.ieee_style import (
    apply_ieee_style, save_fig,
    COLORS, HATCHES, LABELS, METHOD_ORDER,
    FIG_W_2COL, FIG_W_15COL,
)

apply_ieee_style()

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

SCENARIOS    = ["50_low", "50_high", "100_low", "100_high", "150_low", "150_high"]
DISP_LABELS  = ["50\nlow", "50\nhigh", "100\nlow", "100\nhigh", "150\nlow", "150\nhigh"]
DISP_LABELS_H = ["50-low", "50-high", "100-low", "100-high", "150-low", "150-high"]
# DDQN intentionally excluded -- see utils/ieee_style.py METHOD_ORDER comment.
METHOD_PREFIXES = {
    "Static":  "static",
    "XGBoost": "xgb",
    "DQN":     "dqn",
    "CRDDQN":  "crddqn",
}

# ─── Load average interval per method per scenario ────────────────────────────
tau_mean = {m: [] for m in METHOD_ORDER}
tau_std  = {m: [] for m in METHOD_ORDER}
tau_matrix = []   # shape (n_methods, n_scenarios) for heatmap

for method in METHOD_ORDER:
    prefix  = METHOD_PREFIXES[method]
    row_vals = []
    for scenario in SCENARIOS:
        files = [f for f in glob.glob(
            os.path.join(RESULTS_DIR, f"{prefix}_{scenario}_run*.csv"))
            if "actions" not in f]
        avgs = [pd.read_csv(f)["sync_interval"].mean() for f in files]
        tau_mean[method].append(np.mean(avgs) if avgs else 0.0)
        tau_std[method].append(np.std(avgs, ddof=1) if len(avgs) > 1 else 0.0)
        row_vals.append(np.mean(avgs) if avgs else 0.0)
    tau_matrix.append(row_vals)

tau_matrix = np.array(tau_matrix)  # (4, 6)

# ─── Fig 1: Grouped bar chart ─────────────────────────────────────────────────
n       = len(SCENARIOS)
nM      = len(METHOD_ORDER)
width   = 0.18
gap     = 0.03
total   = nM * width + (nM - 1) * gap
x       = np.arange(n)
offsets = np.linspace(-total / 2 + width / 2,
                       total / 2 - width / 2, nM)

fig, ax = plt.subplots(figsize=(FIG_W_2COL, 2.8))

for method, off in zip(METHOD_ORDER, offsets):
    ax.bar(
        x + off, tau_mean[method],
        width=width,
        color=COLORS[method],
        hatch=HATCHES[method],
        edgecolor="white",
        linewidth=0.4,
        label=LABELS[method],
        zorder=3,
    )

ax.set_xticks(x)
ax.set_xticklabels(DISP_LABELS)
ax.set_xlabel("Traffic Scenario\n(vehicles / mobility)")
ax.set_ylabel(r"Mean Sync Interval $\tau$ (steps)")
ax.set_ylim(0, 17)
ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)
ax.xaxis.grid(False)
ax.set_axisbelow(True)

leg = ax.legend(loc="upper right", ncol=2,
                handlelength=1.2, handletextpad=0.4, columnspacing=0.8)
leg.get_frame().set_linewidth(0.5)

fig.tight_layout()
save_fig(fig, os.path.join(RESULTS_DIR, "avg_interval.png"))
plt.close(fig)

# ─── Fig 2: Heatmap (method × scenario) ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(FIG_W_15COL, 2.2))

im = ax.imshow(tau_matrix, aspect="auto", cmap="YlOrRd",
               vmin=2, vmax=15, interpolation="nearest")

# Annotate cells
for i in range(nM):
    for j in range(n):
        val = tau_matrix[i, j]
        color = "white" if val > 11 else "black"
        ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                fontsize=7, color=color, fontweight="bold")

ax.set_xticks(range(n))
ax.set_xticklabels(DISP_LABELS_H, fontsize=7)
ax.set_yticks(range(nM))
ax.set_yticklabels([LABELS[m] for m in METHOD_ORDER], fontsize=7)
ax.set_xlabel("Traffic Scenario (vehicles / mobility)")
ax.set_title(r"Mean Synchronization Interval $\tau$ (steps)", fontsize=8)

cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label(r"$\tau$ (steps)", fontsize=7)
cbar.ax.tick_params(labelsize=6)

ax.tick_params(axis="x", length=0)
ax.tick_params(axis="y", length=0)

for spine in ax.spines.values():
    spine.set_visible(False)

fig.tight_layout()
save_fig(fig, os.path.join(RESULTS_DIR, "avg_interval_heatmap.png"))
plt.close(fig)

print("avg_interval.py done.")