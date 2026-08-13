# utils/scenario.py
#
# IEEE-quality DDQN per-scenario action distribution (stacked bars).
# Shows % of each sync interval chosen per scenario, colored by interval.
# Scenarios split by mobility to show adaptive behavior.
# Output: results/scenario_interval_analysis.png

import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.ieee_style import apply_ieee_style, save_fig, FIG_W_2COL

apply_ieee_style()

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

ACTION_SPACE = [2, 3, 5, 8, 10, 15]
SCENARIOS    = ["50_low", "50_high", "100_low", "100_high", "150_low", "150_high"]
DISP_LABELS  = ["50\nlow", "50\nhigh", "100\nlow", "100\nhigh", "150\nlow", "150\nhigh"]

# Colormap for intervals (sequential, distinguishable)
INTERVAL_COLORS = {
    2:  "#2166AC",   # dark blue
    3:  "#74ADD1",   # medium blue
    5:  "#FEE090",   # yellow
    8:  "#FDAE61",   # orange
    10: "#F46D43",   # red-orange
    15: "#D73027",   # red
}

# ─── Compute per-scenario avg % for each interval ─────────────────────────────
pct_per_scenario = []   # list of dicts {interval: pct}

for scenario in SCENARIOS:
    files = glob.glob(os.path.join(RESULTS_DIR, f"ddqn_{scenario}_run*_actions.csv"))
    run_pcts = []
    for f in files:
        df    = pd.read_csv(f)
        row   = df.iloc[0]
        total = sum(int(row[str(a)]) for a in ACTION_SPACE if str(a) in row)
        if total == 0:
            continue
        pcts = {a: int(row[str(a)]) / total * 100
                for a in ACTION_SPACE if str(a) in row}
        run_pcts.append(pcts)
    if run_pcts:
        avg = {a: np.mean([r.get(a, 0) for r in run_pcts]) for a in ACTION_SPACE}
    else:
        avg = {a: 0 for a in ACTION_SPACE}
    pct_per_scenario.append(avg)

# ─── Plot stacked bars ────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(FIG_W_2COL, 2.8))

x     = np.arange(len(SCENARIOS))
width = 0.5
bottoms = np.zeros(len(SCENARIOS))

for interval in ACTION_SPACE:
    vals = np.array([pct_per_scenario[i].get(interval, 0)
                     for i in range(len(SCENARIOS))])
    if vals.sum() == 0:
        continue
    bars = ax.bar(x, vals, width, bottom=bottoms,
                  color=INTERVAL_COLORS[interval],
                  edgecolor="white", linewidth=0.4,
                  label=f"Interval {interval}", zorder=3)
    # Label segments > 8% to avoid clutter
    for bar, val, bot in zip(bars, vals, bottoms):
        if val > 8:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bot + val / 2,
                    f"{val:.0f}%",
                    ha="center", va="center",
                    fontsize=6, color="black", fontweight="bold")
    bottoms += vals

# Mobility separator — dashed vertical line between low/high pairs
for pos in [0.75, 2.75, 4.75]:
    ax.axvline(pos, color="#aaaaaa", linewidth=0.6, linestyle=":", zorder=1)

ax.set_xticks(x)
ax.set_xticklabels(DISP_LABELS)
ax.set_xlabel("Traffic Scenario\n(vehicles / mobility)")
ax.set_ylabel("Action Selection (%)")
ax.set_ylim(0, 115)
ax.yaxis.grid(False)
ax.xaxis.grid(False)
ax.set_axisbelow(True)

leg = ax.legend(loc="upper right", ncol=2,
                title="Sync Interval",
                title_fontsize=6.5,
                handlelength=1.0, handletextpad=0.4,
                columnspacing=0.6)
leg.get_frame().set_linewidth(0.5)

fig.tight_layout()
save_fig(fig, os.path.join(RESULTS_DIR, "scenario_interval_analysis.png"))
plt.close(fig)
print("scenario.py done.")
