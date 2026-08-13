# utils/scalability.py
import os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.ieee_style import (
    apply_ieee_style, save_fig,
    COLORS, MARKERS, LINESTYLES, LABELS, METHOD_ORDER,
    FIG_W_2COL,
)
# Import from config.py instead of hardcoding speed labels -- a hardcoded
# copy (previously "5-10 m/s" / "15-25 m/s") silently went stale after the
# 2026-07-22 speed revision (Revisi Wajib #1) to config.SPEED_CONFIG's
# current 2-5 m/s / 5-9 m/s Manhattan-calibrated ranges.
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from config import SPEED_CONFIG

apply_ieee_style()

RESULTS_DIR = os.path.join(BASE_DIR, "results")

summary = pd.read_csv(os.path.join(RESULTS_DIR, "summary_results.csv"))
VEHICLE_COUNTS = [50, 100, 150]


def _style_ax(ax, ylabel):
    ax.set_xlabel("Vehicle Density (vehicles)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(VEHICLE_COUNTS)
    ax.set_xlim(40, 160)
    ax.set_ylim(bottom=0)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)


def plot_scalability(mobility):
    subset = summary[summary["Scenario"].str.contains(mobility)].reset_index(drop=True)
    vmin, vmax = SPEED_CONFIG[mobility]
    if mobility == "low":
        mob_label = f"Low Mobility ({vmin}-{vmax} m/s)"
    else:
        mob_label = f"High Mobility ({vmin}-{vmax} m/s)"

    fig, (ax_cost, ax_fail) = plt.subplots(1, 2, figsize=(FIG_W_2COL, 2.6))

    for method in METHOD_ORDER:
        kw = dict(
            color=COLORS[method],
            marker=MARKERS[method],
            linestyle=LINESTYLES[method],
            markersize=4.5,
            linewidth=1.4,
            label=LABELS[method],
        )
        cost_col = method + "_Cost"
        fail_col = method + "_Failure"
        ax_cost.plot(VEHICLE_COUNTS, subset[cost_col].tolist(), **kw)
        ax_fail.plot(VEHICLE_COUNTS, subset[fail_col].tolist(), **kw)

    _style_ax(ax_cost, "Avg. Operational Cost (per step)")
    _style_ax(ax_fail, "Migration Failure Rate (%)")

    # Legend moved OUTSIDE the axes (above the whole figure, spanning both
    # subplots) instead of "upper left" inside ax_fail. An inside legend
    # there overlapped the Static/CR-DDQN curves, which both sit in the
    # 35-48% range right at the plot's upper-left corner for several
    # scenarios under the current calibration -- same class of fix as
    # comparison_total_cost.png / cost_breakdown.py (2026-07-27).
    handles, labels = ax_fail.get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="lower center",
                      bbox_to_anchor=(0.5, 1.02), ncol=len(labels),
                      fontsize=6.5, handlelength=1.5, columnspacing=1.0)
    leg.get_frame().set_linewidth(0.5)

    fig.suptitle(mob_label, fontsize=8, y=1.14)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "scalability_" + mobility + ".png")
    save_fig(fig, out)
    plt.close(fig)


plot_scalability("low")
plot_scalability("high")
print("scalability.py done.")