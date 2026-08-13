# utils/cost_breakdown.py
# Decomposes joint_cost into sync overhead (alpha/tau) and failure penalty.
# Outputs: cost_component_sync.png, cost_component_failure.png, cost_stacked.png

import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.ieee_style import (
    apply_ieee_style, save_fig,
    COLORS, HATCHES, LABELS, METHOD_ORDER, FIG_W_2COL,
)

apply_ieee_style()

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Import ALPHA from config.py instead of hardcoding a local copy -- a
# hardcoded duplicate silently goes stale if config.py's ALPHA ever changes
# again (it already has, twice, during the 2026-07-24 recalibration).
sys.path.insert(0, BASE_DIR)
from config import ALPHA

SCENARIOS   = ["50_low","50_high","100_low","100_high","150_low","150_high"]
DISP_LABELS = ["50\nlow","50\nhigh","100\nlow","100\nhigh","150\nlow","150\nhigh"]
# DDQN intentionally excluded -- see utils/ieee_style.py METHOD_ORDER comment.
# REVERTED 2026-08-09: back to plain "xgb"/"crddqn" -- see utils/compare.py's
# METHOD_PREFIXES comment for the full story. Short version: the "_l2" suffix
# from the 2026-08-01 risk_lambda=2.0 deployment never matched what main.py
# actually writes to disk (always plain "xgb_"/"crddqn_" filenames), and the
# RISK_LAMBDA pivot to 1.5 (2026-08-08) made it doubly stale. This was
# silently zeroing out XGBoost and CR-DDQN in every chart below.
PREFIXES    = {"Static":"static","XGBoost":"xgb","DQN":"dqn","CRDDQN":"crddqn"}

sync_mean = {m:[] for m in METHOD_ORDER}
sync_std  = {m:[] for m in METHOD_ORDER}
fail_mean = {m:[] for m in METHOD_ORDER}
fail_std  = {m:[] for m in METHOD_ORDER}

for scenario in SCENARIOS:
    for method in METHOD_ORDER:
        prefix = PREFIXES[method]
        files = [f for f in glob.glob(
            os.path.join(RESULTS_DIR, prefix+"_"+scenario+"_run*.csv"))
            if "actions" not in f]
        sv, fv = [], []
        for fp in files:
            df = pd.read_csv(fp)
            sc = (ALPHA / df["sync_interval"]).mean()
            fc = max(df["joint_cost"].mean() - sc, 0.0)
            sv.append(sc); fv.append(fc)
        sync_mean[method].append(np.mean(sv) if sv else 0.0)
        sync_std[method].append(np.std(sv, ddof=1) if len(sv)>1 else 0.0)
        fail_mean[method].append(np.mean(fv) if fv else 0.0)
        fail_std[method].append(np.std(fv, ddof=1) if len(fv)>1 else 0.0)


def grouped_bars(ax, means, stds, ylabel):
    n = len(SCENARIOS)
    nM = len(METHOD_ORDER)
    w = 0.18; gap = 0.03
    total = nM*w + (nM-1)*gap
    x = np.arange(n)
    offs = np.linspace(-total/2+w/2, total/2-w/2, nM)
    for m, off in zip(METHOD_ORDER, offs):
        ax.bar(x+off, means[m], width=w,
               color=COLORS[m], hatch=HATCHES[m], edgecolor="white",
               linewidth=0.4, zorder=3, label=LABELS[m])
    ax.set_xticks(x); ax.set_xticklabels(DISP_LABELS)
    ax.set_xlabel("Traffic Scenario\n(vehicles / mobility)")
    ax.set_ylabel(ylabel)

    # Compute headroom from actual data instead of relying on matplotlib's
    # default ~5% autoscale margin -- same fix as utils/compare.py's
    # comparison_total_cost.png (2026-07-27): with today's recalibrated cost
    # scale, the tallest bar can sit close enough to the top that an
    # inside-axes legend occludes it.
    max_val = max(max(means[m]) for m in METHOD_ORDER if means[m])
    ax.set_ylim(bottom=0, top=max_val * 1.30 if max_val > 0 else None)

    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)
    ax.xaxis.grid(False); ax.set_axisbelow(True)
    # Legend placed above the axes (not "upper right" inside it) so it can
    # never overlap a tall bar regardless of which scenario/method is tallest.
    leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                    ncol=nM, handlelength=1.2, handletextpad=0.4,
                    columnspacing=0.8)
    leg.get_frame().set_linewidth(0.5)


# Fig 1: sync overhead
fig, ax = plt.subplots(figsize=(FIG_W_2COL, 2.8))
grouped_bars(ax, sync_mean, sync_std, "Sync Overhead (alpha/tau, per step)")
fig.tight_layout()
save_fig(fig, os.path.join(RESULTS_DIR, "cost_component_sync.png"))
plt.close(fig)

# Fig 2: failure penalty
fig, ax = plt.subplots(figsize=(FIG_W_2COL, 2.8))
grouped_bars(ax, fail_mean, fail_std, "Failure Penalty (beta*n_fail, per step)")
fig.tight_layout()
save_fig(fig, os.path.join(RESULTS_DIR, "cost_component_failure.png"))
plt.close(fig)

# Fig 3: stacked
n = len(SCENARIOS)
nM = len(METHOD_ORDER)
w = 0.18; gap = 0.03
total = nM*w + (nM-1)*gap
x = np.arange(n)
offs = np.linspace(-total/2+w/2, total/2-w/2, nM)

# REDESIGNED 2026-07-27 (Revisi Wajib #2 -- "grafik decomposition tidak
# jelas bagaimana bacanya"): the previous version distinguished the two
# stacked components (sync overhead vs. failure penalty) ONLY by alpha
# transparency (1.0 vs 0.4) on top of an otherwise identical color+hatch --
# a difference too subtle to read reliably, especially in grayscale/print.
# Now: method is still encoded by COLOR (consistent with every other figure
# in this thesis), but the COMPONENT (sync vs. failure) is encoded by a
# clearly distinct HATCH pattern at full opacity, giving two independent,
# unambiguous visual channels instead of one color/hatch channel plus a
# hard-to-perceive alpha channel.
SYNC_HATCH = ""       # solid fill = sync overhead (alpha/tau)
FAIL_HATCH = "///"    # diagonal hatch = failure penalty (beta*n_fail)

fig, ax = plt.subplots(figsize=(FIG_W_2COL, 2.8))
for m, off in zip(METHOD_ORDER, offs):
    ax.bar(x+off, sync_mean[m], w, color=COLORS[m], hatch=SYNC_HATCH,
           edgecolor="white", linewidth=0.4, zorder=3, label=LABELS[m])
    ax.bar(x+off, fail_mean[m], w, bottom=sync_mean[m],
           color=COLORS[m], hatch=FAIL_HATCH, edgecolor="white",
           linewidth=0.4, zorder=3)
ax.set_xticks(x); ax.set_xticklabels(DISP_LABELS)
ax.set_xlabel("Traffic Scenario\n(vehicles / mobility)")
ax.set_ylabel("Operational Cost (per step)")

# Headroom from actual (sync+failure) stacked totals -- see grouped_bars()
# comment above for why this replaced a bare bottom=0 autoscale.
stacked_totals = [sync_mean[m][i] + fail_mean[m][i]
                  for m in METHOD_ORDER for i in range(n)]
max_stack = max(stacked_totals) if stacked_totals else 0.0
ax.set_ylim(bottom=0, top=max_stack * 1.30 if max_stack > 0 else None)

ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)
ax.xaxis.grid(False); ax.set_axisbelow(True)

# Two-row legend ABOVE the axes: first row = method (color), second row =
# component (hatch pattern only, neutral gray face so it reads as "pattern
# key" rather than an extra method). Placing both rows outside the axes
# (not "upper right" inside it) removes any chance of bar occlusion.
#
# NOTE: method_handles use hatch=SYNC_HATCH ("", solid), NOT HATCHES[m] --
# in THIS chart, hatch is reserved entirely for the component channel (sync
# vs. failure), so method is encoded by color alone. Giving the legend
# swatches the per-method hatch (as every other figure in this thesis does)
# would make the legend not match what's actually drawn on the bars --
# exactly the kind of mismatch that caused the "tidak jelas bagaimana
# bacanya" complaint in the first place. Method-hatch is unique to
# comparison_total_cost.png / comparison_failure_rate.png, where hatch is
# free to encode method because there's no second (component) channel to
# compete with it.
method_handles = [Patch(facecolor=COLORS[m], hatch=SYNC_HATCH,
                 edgecolor="white", label=LABELS[m]) for m in METHOD_ORDER]
component_handles = [
    Patch(facecolor="white", hatch=SYNC_HATCH, edgecolor="black",
          label="Sync overhead (alpha/tau)"),
    Patch(facecolor="white", hatch=FAIL_HATCH, edgecolor="black",
          label="Failure penalty (beta*n_fail)"),
]
leg1 = ax.legend(handles=method_handles, loc="lower left",
                 bbox_to_anchor=(0.0, 1.02), ncol=len(METHOD_ORDER),
                 handlelength=1.2, handletextpad=0.4, columnspacing=0.8,
                 fontsize=6, title="Method", title_fontsize=6)
leg1.get_frame().set_linewidth(0.5)
ax.add_artist(leg1)
leg2 = ax.legend(handles=component_handles, loc="lower right",
                 bbox_to_anchor=(1.0, 1.02), ncol=1,
                 handlelength=1.5, handletextpad=0.4,
                 fontsize=6, title="Cost component", title_fontsize=6)
leg2.get_frame().set_linewidth(0.5)
fig.tight_layout()
save_fig(fig, os.path.join(RESULTS_DIR, "cost_stacked.png"))
plt.close(fig)

# Fig 4: raw migration cost (direct from CSV migration_cost column)
mig_mean = {m: [] for m in METHOD_ORDER}
mig_std  = {m: [] for m in METHOD_ORDER}

for scenario in SCENARIOS:
    for method in METHOD_ORDER:
        prefix = PREFIXES[method]
        files = [f for f in glob.glob(
            os.path.join(RESULTS_DIR, prefix + "_" + scenario + "_run*.csv"))
            if "actions" not in f]
        vals = [pd.read_csv(fp)["migration_cost"].mean() for fp in files]
        mig_mean[method].append(np.mean(vals) if vals else 0.0)
        mig_std[method].append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)

fig, ax = plt.subplots(figsize=(FIG_W_2COL, 2.8))
grouped_bars(ax, mig_mean, mig_std, "Avg. Migration Cost")
fig.tight_layout()
save_fig(fig, os.path.join(RESULTS_DIR, "migration_cost_breakdown.png"))
plt.close(fig)

print("cost_breakdown.py done.")