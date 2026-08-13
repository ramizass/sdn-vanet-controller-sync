# utils/action_distribution.py
#
# IEEE-quality DQN vs CR-DDQN action distribution comparison.
# Shows aggregate % of each sync interval selected by each RL method
# across all scenarios and runs, as side-by-side grouped bars.
# DDQN intentionally excluded -- see utils/ieee_style.py METHOD_ORDER comment.
# Output: results/action_distribution.png

import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.ieee_style import apply_ieee_style, save_fig, COLORS, LABELS, FIG_W_2COL

apply_ieee_style()

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

ACTION_SPACE = [2, 3, 5, 8, 10, 15]

# Only the RL methods that emit *_actions.csv (see main.py's action_counter
# logging). Static/XGBoost don't produce per-run action-count files.
# REVERTED 2026-08-09: back to plain "crddqn" -- see utils/compare.py's
# METHOD_PREFIXES comment. The "_l2" suffix never matched main.py's actual
# "crddqn_<scenario>_run<n>_actions.csv" filenames, so the glob below found
# zero files and this chart's CR-DDQN bar was silently all-zero (N=0).
RL_METHODS = ["DQN", "CRDDQN"]
PREFIXES   = {"DQN": "dqn", "CRDDQN": "crddqn"}


def aggregate_actions(prefix):
    counts = {a: 0 for a in ACTION_SPACE}
    # Pattern restricted to "{prefix}_<digit>..._actions.csv" (scenario
    # labels always start with a vehicle count, e.g. "50_low") -- a bare
    # "{prefix}_*_actions.csv" glob also matches the risk-lambda sensitivity
    # sweep's exploratory checkpoints (crddqn_l0.7_*_actions.csv,
    # crddqn_l2_*_actions.csv, tested 2026-07-27 while picking the final
    # RISK_LAMBDA), silently pooling three different models' behavior into
    # one "CR-DDQN (Proposed)" bar. Restricting to a leading digit excludes
    # the "crddqn_l<lambda>_..." files (which start with a letter) so this
    # chart reflects only the final, deployed checkpoint.
    for f in glob.glob(os.path.join(RESULTS_DIR, f"{prefix}_[0-9]*_actions.csv")):
        df = pd.read_csv(f)
        for a in ACTION_SPACE:
            col = str(a)
            if col in df.columns:
                counts[a] += int(df[col].iloc[0])
    total = sum(counts.values())
    if total == 0:
        return [0] * len(ACTION_SPACE), total
    pcts = [counts[a] / total * 100 for a in ACTION_SPACE]
    return pcts, total


pcts_by_method = {}
n_by_method = {}
for method in RL_METHODS:
    pcts, n = aggregate_actions(PREFIXES[method])
    pcts_by_method[method] = pcts
    n_by_method[method] = n

x       = np.arange(len(ACTION_SPACE))
nM      = len(RL_METHODS)
width   = 0.22
gap     = 0.03
total_w = nM * width + (nM - 1) * gap
offsets = np.linspace(-total_w / 2 + width / 2, total_w / 2 - width / 2, nM)

fig, ax = plt.subplots(figsize=(FIG_W_2COL, 2.6))

for method, off in zip(RL_METHODS, offsets):
    pcts = pcts_by_method[method]
    bars = ax.bar(x + off, pcts, width,
                  color=COLORS[method], edgecolor="white",
                  linewidth=0.5, zorder=3, label=LABELS[method])
    for bar, pct in zip(bars, pcts):
        if pct > 1.0:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.8,
                    f"{pct:.1f}%", ha="center", va="bottom", fontsize=5.5)

ax.set_xticks(x)
ax.set_xticklabels([str(a) for a in ACTION_SPACE])
ax.set_xlabel("Synchronization Interval (steps)")
ax.set_ylabel("Selection Frequency (%)")
ax.set_ylim(0, max(max(p) for p in pcts_by_method.values()) * 1.3)
ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)
ax.xaxis.grid(False)
ax.set_axisbelow(True)

n_label = "  |  ".join(f"{method} N={n_by_method[method]:,}" for method in RL_METHODS)
ax.text(0.02, 0.97, n_label,
        transform=ax.transAxes, ha="left", va="top",
        fontsize=6, color="#555555")

leg = ax.legend(loc="upper right")
leg.get_frame().set_linewidth(0.5)

fig.tight_layout()
save_fig(fig, os.path.join(RESULTS_DIR, "action_distribution.png"))
plt.close(fig)
print("action_distribution.py done.")