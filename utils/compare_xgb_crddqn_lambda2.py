# utils/compare_xgb_crddqn_lambda2.py
#
# Grouped-bar comparison, per traffic scenario, of:
#   - XGBoost (risk_lambda=1.0, headline baseline, models/xgb_model.pkl)
#   - XGBoost (risk_lambda=2.0, relabeled to match CR-DDQN's deployed
#     objective, models/xgb_l2_model.pkl -- see train_xgb.py --risk-lambda)
#   - CR-DDQN (risk_lambda=2.0, deployed headline checkpoint)
#
# Built 2026-08-01 to answer directly: "when XGBoost is relabeled with the
# SAME risk weighting CR-DDQN is deployed at, does CR-DDQN still win?" --
# the fair, same-objective comparison the aggregate summary_results.csv
# cannot show (it only has the risk_lambda=1.0 XGBoost column).
#
# Reads raw per-run CSVs directly from results/ (all three sources now live
# there directly, no separate backup subfolder -- see
# utils/lambda_sensitivity_final.py's LAMBDA_SOURCES for the equivalent
# lookup used by the lambda-sweep chart).
#
# Output: results/comparison_xgb_crddqn_lambda2_cost.png
#         results/comparison_xgb_crddqn_lambda2_failure.png

import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.ieee_style import apply_ieee_style, save_fig, FIG_W_2COL

apply_ieee_style()

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

SCENARIOS = ["50_low", "50_high", "100_low", "100_high", "150_low", "150_high"]
SCENARIO_LABELS = ["50\nlow", "50\nhigh", "100\nlow", "100\nhigh", "150\nlow", "150\nhigh"]

# (key, filename prefix, display label, color, hatch)
METHODS = [
    ("xgb1",   "xgb",       "XGBoost (λ=1, headline)", "#E69F00", "///"),
    ("xgb2",   "xgb_l2",    "XGBoost (λ=2, relabeled)", "#56B4E9", "\\\\\\\\"),
    ("crddqn", "crddqn_l2", "CR-DDQN (λ=2, deployed)",  "#FF7F0E", "..."),
]


def load_scenario_means(prefix):
    """Per-scenario (mean cost, mean failure%) for this method's raw CSVs."""
    costs, fails = [], []
    for sc in SCENARIOS:
        pattern = os.path.join(RESULTS_DIR, f"{prefix}_{sc}_run*.csv")
        files = [f for f in glob.glob(pattern) if "actions" not in f]
        if not files:
            print(f"  [skip] {prefix}_{sc}: no run files found")
            costs.append(np.nan)
            fails.append(np.nan)
            continue
        c, fr = [], []
        for fp in files:
            df = pd.read_csv(fp)
            c.append(df["joint_cost"].mean())
            fr.append(df["failure_rate"].mean() * 100)
        costs.append(float(np.mean(c)))
        fails.append(float(np.mean(fr)))
    return costs, fails


def grouped_bars(ax, data, ylabel, title, value_fmt="{:.3f}"):
    n_methods = len(data)
    n_groups = len(SCENARIOS)
    width = 0.8 / n_methods
    x = np.arange(n_groups)

    for i, (key, label, color, hatch, values) in enumerate(data):
        offset = (i - (n_methods - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=label, color=color,
                       edgecolor="black", linewidth=0.4, hatch=hatch, zorder=3)
        for b, v in zip(bars, values):
            if np.isnan(v):
                continue
            ax.annotate(value_fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 2),
                        ha="center", fontsize=5.5)

    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIO_LABELS)
    ax.set_xlabel("Traffic Scenario (vehicles / speed)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=8)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)


def main():
    all_costs, all_fails = {}, {}
    for key, prefix, label, color, hatch in METHODS:
        costs, fails = load_scenario_means(prefix)
        all_costs[key] = costs
        all_fails[key] = fails
        print(f"{label:<28}: " +
              "  ".join(f"{sc}={c:.4f}/{f:.1f}%" for sc, c, f in zip(SCENARIOS, costs, fails)))

    # ─── Cost chart ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(FIG_W_2COL, 3.4))
    data = [(key, label, color, hatch, all_costs[key]) for key, _, label, color, hatch in METHODS]
    grouped_bars(ax, data, "Mean Joint Cost (per step)",
                 "XGBoost vs. CR-DDQN under the SAME risk weighting (λ=2)")
    # Legend placed ABOVE the axes (not inside) so it never overlaps a bar's
    # data-label annotation, regardless of which group happens to be tallest.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.10), ncol=3, frameon=True)
    fig.tight_layout()
    save_fig(fig, os.path.join(RESULTS_DIR, "comparison_xgb_crddqn_lambda2_cost.png"))
    plt.close(fig)

    # ─── Failure rate chart ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(FIG_W_2COL, 3.4))
    data = [(key, label, color, hatch, all_fails[key]) for key, _, label, color, hatch in METHODS]
    grouped_bars(ax, data, "Mean Migration Failure Rate (%)",
                 "XGBoost vs. CR-DDQN under the SAME risk weighting (λ=2)",
                 value_fmt="{:.1f}")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.10), ncol=3, frameon=True)
    fig.tight_layout()
    save_fig(fig, os.path.join(RESULTS_DIR, "comparison_xgb_crddqn_lambda2_failure.png"))
    plt.close(fig)

    # ─── Overall means ─────────────────────────────────────────────────────
    print("\n=== Overall mean across 6 scenarios ===")
    for key, prefix, label, color, hatch in METHODS:
        c = np.nanmean(all_costs[key])
        f = np.nanmean(all_fails[key])
        print(f"  {label:<28} cost={c:.4f}  failure={f:.2f}%")

    print("\ncompare_xgb_crddqn_lambda2.py done.")


if __name__ == "__main__":
    main()
