# utils/compare.py
#
# IEEE-quality comparison bar charts.
# Outputs: results/comparison_total_cost.png
#          results/comparison_failure_rate.png
#          results/summary_results.csv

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
    FIG_W_2COL,
)

apply_ieee_style()

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

SCENARIOS      = ["50_low", "50_high", "100_low", "100_high", "150_low", "150_high"]
DISP_LABELS    = ["50\nlow", "50\nhigh", "100\nlow", "100\nhigh", "150\nlow", "150\nhigh"]
# DDQN intentionally excluded here -- see utils/ieee_style.py METHOD_ORDER
# comment. Its raw results are still produced by main.py and available for
# the multi-seed regret table / appendix, just not in these headline charts.
#
# REVERTED 2026-08-09: back to plain "xgb"/"crddqn" (was briefly "xgb_l2"/
# "crddqn_l2" from 2026-08-01 to 2026-08-08, when the deployed checkpoint
# was risk_lambda=2.0 and both baselines were relabeled to match it -- see
# git history / prior comment for that rationale). RISK_LAMBDA was then
# pivoted to 1.5 (config.py, 2026-08-08 revision cycle), but main.py's
# evaluation loop always writes plain "xgb_"/"crddqn_" filenames regardless
# of which lambda checkpoint XGBPolicy()/CRDDQNPolicy() load internally --
# it never wrote "_l2"-suffixed files in the first place for the headline
# run. This left METHOD_PREFIXES pointing at files that don't exist,
# silently producing an empty (all-NaN) glob match for XGBoost and CR-DDQN
# in every chart this script generates -- confirmed by find/ls turning up
# zero "xgb_l2_*_run*.csv" / "crddqn_l2_*_run*.csv" files anywhere in
# results/. Reverting to plain prefixes matches what main.py actually
# produces and restores both methods' bars.
METHOD_PREFIXES = {"Static": "static", "XGBoost": "xgb", "DQN": "dqn", "CRDDQN": "crddqn"}
NUM_RUNS       = 2

# ─── Load raw per-run data ────────────────────────────────────────────────────
cost_mean = {m: [] for m in METHOD_ORDER}
cost_std  = {m: [] for m in METHOD_ORDER}
fail_mean = {m: [] for m in METHOD_ORDER}
fail_std  = {m: [] for m in METHOD_ORDER}

for scenario in SCENARIOS:
    for method in METHOD_ORDER:
        prefix = METHOD_PREFIXES[method]
        files = [f for f in glob.glob(
            os.path.join(RESULTS_DIR, f"{prefix}_{scenario}_run*.csv"))
            if "actions" not in f]
        costs  = [pd.read_csv(f)["joint_cost"].mean() for f in files]
        fails  = [pd.read_csv(f)["failure_rate"].mean() * 100 for f in files]
        cost_mean[method].append(np.mean(costs))
        cost_std[method].append(np.std(costs, ddof=1) if len(costs) > 1 else 0)
        fail_mean[method].append(np.mean(fails))
        fail_std[method].append(np.std(fails, ddof=1) if len(fails) > 1 else 0)

# ─── Save summary CSV ─────────────────────────────────────────────────────────
summary_rows = []
for i, sc in enumerate(SCENARIOS):
    row = {"Scenario": sc.replace("_", "-")}
    for m in METHOD_ORDER:
        row[f"{m}_Cost"]    = cost_mean[m][i]
        row[f"{m}_Failure"] = fail_mean[m][i]
    summary_rows.append(row)
pd.DataFrame(summary_rows).to_csv(
    os.path.join(RESULTS_DIR, "summary_results.csv"), index=False)

# ─── Helper: grouped bar chart ────────────────────────────────────────────────
def grouped_bars(ax, means, stds, ylabel, ylim_top=None):
    n      = len(SCENARIOS)
    nM     = len(METHOD_ORDER)
    width  = 0.18
    gap    = 0.03
    total  = nM * width + (nM - 1) * gap
    x      = np.arange(n)
    offsets = np.linspace(-total / 2 + width / 2,
                           total / 2 - width / 2, nM)
    for method, off in zip(METHOD_ORDER, offsets):
        ax.bar(
            x + off,
            means[method],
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
    ax.set_ylabel(ylabel)

    # ylim_top used to be hardcoded (e.g. 0.095 for the cost chart) back when
    # costs were calibrated to that scale. RE-RECALIBRATION (2026-07-24, v2 --
    # see config.py) pushed real costs up to ~0.43 (CRDDQN at 150-high), so a
    # stale fixed ceiling clipped tall bars right at the top of the axes --
    # exactly where the "upper right" legend sits, causing bars and legend to
    # overlap/occlude each other. Compute the ceiling from the ACTUAL data
    # instead, with headroom, so this stays correct across future
    # recalibrations without needing another hardcoded constant.
    if ylim_top is None:
        max_val = max(max(means[m]) for m in METHOD_ORDER)
        ylim_top = max_val * 1.30

    ax.set_ylim(bottom=0, top=ylim_top)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)

    # Legend moved OUTSIDE the plot area (above the axes, one row) instead of
    # "upper right" inside it. Headroom alone isn't reliable protection here:
    # whichever scenario happens to have the tallest bar (currently 150-high)
    # can still sit directly under an inside-legend if the data changes
    # again. Placing it above the axes entirely removes the possibility of
    # bar/legend occlusion regardless of future cost-scale changes.
    leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                    ncol=nM, handlelength=1.2, handletextpad=0.4,
                    columnspacing=0.8, frameon=True)
    leg.get_frame().set_linewidth(0.5)

# ─── Total Cost ───────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(FIG_W_2COL, 2.8))
grouped_bars(ax, cost_mean, cost_std,
             "Mean Operational Cost per Step")
fig.tight_layout()
save_fig(fig, os.path.join(RESULTS_DIR, "comparison_total_cost.png"))
plt.close(fig)

# ─── Failure Rate ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(FIG_W_2COL, 2.8))
grouped_bars(ax, fail_mean, fail_std,
             "Migration Failure Rate (%)")
fig.tight_layout()
save_fig(fig, os.path.join(RESULTS_DIR, "comparison_failure_rate.png"))
plt.close(fig)

print("compare.py done.")