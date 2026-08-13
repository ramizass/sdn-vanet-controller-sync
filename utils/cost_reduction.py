# utils/cost_reduction.py
#
# IEEE-quality cost reduction chart.
# Shows percentage cost reduction vs. the Static baseline for each adaptive
# method (XGBoost, DQN, DDQN, CR-DDQN) across all 6 traffic scenarios.
#
# Formula: reduction(%) = (C_static - C_method) / C_static * 100
# Positive value = method is cheaper than Static.
#
# Output: results/cost_reduction.png

import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.ieee_style import (
    apply_ieee_style, save_fig,
    COLORS, HATCHES, LABELS,
    FIG_W_2COL,
)

apply_ieee_style()

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

summary = pd.read_csv(os.path.join(RESULTS_DIR, "summary_results.csv"))

SCENARIOS    = summary["Scenario"].tolist()
DISP_LABELS  = [s.replace("-", "\n") for s in SCENARIOS]
# DDQN intentionally excluded -- see utils/ieee_style.py METHOD_ORDER comment.
METHODS      = ["XGBoost", "DQN", "CRDDQN"]    # vs. Static baseline

# ─── Compute % reduction vs Static ───────────────────────────────────────────
reductions = {m: [] for m in METHODS}
for _, row in summary.iterrows():
    c_static = row["Static_Cost"]
    for m in METHODS:
        red = (c_static - row[f"{m}_Cost"]) / c_static * 100.0
        reductions[m].append(red)

# ─── Plot ─────────────────────────────────────────────────────────────────────
n       = len(SCENARIOS)
nM      = len(METHODS)
width   = 0.22
gap     = 0.04
total   = nM * width + (nM - 1) * gap
x       = np.arange(n)
offsets = np.linspace(-total / 2 + width / 2,
                       total / 2 - width / 2, nM)

fig, ax = plt.subplots(figsize=(FIG_W_2COL, 2.8))

for method, off in zip(METHODS, offsets):
    vals = reductions[method]
    bars = ax.bar(
        x + off, vals, width,
        color=COLORS[method],
        hatch=HATCHES[method],
        edgecolor="white",
        linewidth=0.4,
        label=LABELS[method],
        zorder=3,
    )
    # Annotate bars with value
    for bar, v in zip(bars, vals):
        va  = "bottom" if v >= 0 else "top"
        ypos = bar.get_height() + 0.5 if v >= 0 else bar.get_height() - 0.5
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f"{v:.0f}%", ha="center", va=va, fontsize=5.5, color="#333333")

# Zero baseline
ax.axhline(0, color="#555555", linewidth=0.7, linestyle="-", zorder=2)
ax.text(n - 0.5, 1.5, "← Single-τ baseline (0%)",
        fontsize=5.5, color="#555555", ha="right")

ax.set_xticks(x)
ax.set_xticklabels(DISP_LABELS)
ax.set_xlabel("Traffic Scenario\n(vehicles / mobility)")
ax.set_ylabel("Cost Reduction vs. Single-τ (%)")
ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)
ax.xaxis.grid(False)
ax.set_axisbelow(True)

leg = ax.legend(loc="lower right", ncol=1,
                handlelength=1.2, handletextpad=0.4)
leg.get_frame().set_linewidth(0.5)

fig.tight_layout()
save_fig(fig, os.path.join(RESULTS_DIR, "cost_reduction.png"))
plt.close(fig)
print("cost_reduction.py done.")