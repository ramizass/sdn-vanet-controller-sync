# utils/lambda_sensitivity_final.py
#
# Two-panel line chart: "Sensitivity to the Risk-Weighting Parameter
# (RISK_LAMBDA)", for the full sweep actually evaluated via real SUMO/
# Mininet-WiFi runs for this thesis (RISK_LAMBDA in
# {0.5, 0.7, 1.0, 1.5, 2.0, 3.0}), all run inside this SAME results/ folder
# rather than in separate sibling experiment folders.
#
# This replaces the earlier lambda_sensitivity_final.png, which was
# produced by an ad-hoc, un-committed script during a previous session and
# was not reproducible from a checked-in file. This script re-derives the
# identical figure directly from the per-run CSVs already in results/, with
# no hardcoded numbers, so it can be regenerated at any time via
# `python -m utils.lambda_sensitivity_final` or through run_all_plots.py.
#
# NOTE: utils/lambda_sensitivity_plot.py is a DIFFERENT, earlier script
# written for a 6-point sweep (lambda in {0.5,1,1.5,2,3,5}) stored across
# separate sibling folders (sdn_vanet_17_l<lambda>/). That sweep was never
# completed for this thesis's final results; this script covers the sweep
# that WAS actually run in THIS project folder and is the one referenced by
# Bab 4, Section 4.10 ("Sensitivity to the Risk-Weighting Parameter").
#
# CORRECTED 2026-07-31 (see LAMBDA_SOURCES below): the original
# LAMBDA_PREFIXES mapping wrongly assumed the plain "crddqn_*_run*.csv"
# files were the lambda=1.0 checkpoint's output. They were never that --
# those files were lambda=2.0's headline-run output, moved to
# results/lambda2_backup/ when lambda=2.0 was re-confirmed as the deployed
# checkpoint after the lambda=0.7 real-SUMO regression (see config.py's
# RISK_LAMBDA history). Real lambda=1.0 data lives under its own
# crddqn_l1_* prefix.
#
# RE-CORRECTED 2026-08-01: this file was found reverted to the old buggy
# LAMBDA_PREFIXES version after a folder re-sync from the execution
# machine wiped the previous fix -- redone here. Also: the files inside
# results/lambda2_backup/ were renamed from the old untagged
# "crddqn_<scenario>_run*.csv" to "crddqn_l2_<scenario>_run*.csv" (2026-08-01)
# to match the naming convention used by every other lambda in the sweep,
# so LAMBDA_SOURCES' prefix for 2.0 changed from "crddqn" to "crddqn_l2"
# accordingly. Lambda=3.0 was added now that its real-SUMO evaluation has
# completed.
#
# Output: results/lambda_sensitivity_final.png

import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.ieee_style import apply_ieee_style, save_fig, COLORS, FIG_W_2COL

apply_ieee_style()

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

SCENARIOS = ["50_low", "50_high", "100_low", "100_high", "150_low", "150_high"]

# lambda value -> (filename prefix, results subdirectory) used for that
# checkpoint's real-SUMO evaluation CSVs. Verified against the actual files
# on disk: every lambda now has its own crddqn_l<lambda>_* prefix directly
# in results/ (via main_lambda_sweep_eval.py) -- lambda=2.0's data was
# renamed from untagged "crddqn_*" to "crddqn_l2_*" on 2026-08-01 (to match
# the rest of the sweep's naming) and its files were subsequently moved out
# of the now-removed results/lambda2_backup/ subfolder straight into
# results/, so it uses RESULTS_DIR like every other lambda -- no more
# special-cased subdirectory.
LAMBDA_SOURCES = {
    0.5: ("crddqn_l0.5", RESULTS_DIR),
    0.7: ("crddqn_l0.7", RESULTS_DIR),
    1.0: ("crddqn_l1",   RESULTS_DIR),
    1.5: ("crddqn_l1.5", RESULTS_DIR),
    2.0: ("crddqn_l2",   RESULTS_DIR),
    3.0: ("crddqn_l3",   RESULTS_DIR),
}


def load_point(prefix, source_dir):
    """Mean (cost, failure%) for this lambda checkpoint, averaged across
    all 6 traffic scenarios and all seeds/runs found for each scenario."""
    costs, fails = [], []
    for scenario in SCENARIOS:
        pattern = os.path.join(source_dir, f"{prefix}_{scenario}_run*.csv")
        files = [f for f in glob.glob(pattern) if "actions" not in f]
        if not files:
            print(f"  [skip] {prefix}_{scenario}: no run files found in {source_dir}")
            continue
        for fp in files:
            df = pd.read_csv(fp)
            costs.append(df["joint_cost"].mean())
            fails.append(df["failure_rate"].mean() * 100)
    if not costs:
        return None
    return float(np.mean(costs)), float(np.mean(fails))


def main():
    lambdas = sorted(LAMBDA_SOURCES.keys())
    used_lambdas, costs, fails = [], [], []

    for lam in lambdas:
        prefix, source_dir = LAMBDA_SOURCES[lam]
        pt = load_point(prefix, source_dir)
        if pt is None:
            continue
        used_lambdas.append(lam)
        costs.append(pt[0])
        fails.append(pt[1])
        print(f"  RISK_LAMBDA={lam:<4g} cost={pt[0]:.4f}  failure={pt[1]:.2f}%")

    if not used_lambdas:
        print("No CR-DDQN lambda-sweep run files found in results/.")
        return

    x = np.arange(len(used_lambdas))
    xticklabels = [f"{l:g}" for l in used_lambdas]
    line_color = COLORS["CRDDQN"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W_2COL, 2.9))

    # ─── Panel 1: Mean Joint Cost vs. RISK_LAMBDA ─────────────────────────
    ax1.plot(x, costs, color=line_color, marker="o", markersize=5,
              linewidth=1.4, zorder=3)
    for xi, c in zip(x, costs):
        ax1.annotate(f"{c:.3f}", (xi, c), textcoords="offset points",
                     xytext=(0, 6), ha="center", fontsize=6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xticklabels)
    ax1.set_xlabel(r"RISK_LAMBDA ($\lambda_{risk}$)")
    ax1.set_ylabel("Mean Joint Cost (per step)")
    ax1.set_title("Mean Joint Cost", fontsize=8)
    ax1.set_ylim(bottom=0, top=max(costs) * 1.25)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)
    ax1.xaxis.grid(False)
    ax1.set_axisbelow(True)

    # ─── Panel 2: Mean Failure Rate (%) vs. RISK_LAMBDA ───────────────────
    ax2.plot(x, fails, color=line_color, marker="o", markersize=5,
              linewidth=1.4, zorder=3)
    for xi, f in zip(x, fails):
        ax2.annotate(f"{f:.1f}%", (xi, f), textcoords="offset points",
                     xytext=(0, 6), ha="center", fontsize=6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(xticklabels)
    ax2.set_xlabel(r"RISK_LAMBDA ($\lambda_{risk}$)")
    ax2.set_ylabel("Mean Migration Failure Rate (%)")
    ax2.set_title("Mean Failure Rate", fontsize=8)
    ax2.set_ylim(bottom=0, top=max(fails) * 1.25)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)
    ax2.xaxis.grid(False)
    ax2.set_axisbelow(True)

    fig.suptitle(r"Sensitivity of CR-DDQN to RISK_LAMBDA",
                 fontsize=7.5, y=1.06)
    fig.tight_layout()
    save_fig(fig, os.path.join(RESULTS_DIR, "lambda_sensitivity_final.png"))
    plt.close(fig)
    print("lambda_sensitivity_final.py done.")


if __name__ == "__main__":
    main()
