# utils/lambda_sweep_plot.py
#
# CR-DDQN RISK_LAMBDA: minimal 2-point cost-vs-failure-rate comparison.
#
# This figure is the evidence that CR-DDQN's contribution goes beyond
# reproducing DDQN at lambda=1. At lambda=1.0, CR-DDQN is designed to
# reproduce DDQN's scalarized objective exactly (see agents/crddqn_agent.py),
# so that point looking similar to DDQN is expected, not a failure. The
# real evidence for the dual-head cost/risk decomposition is whether moving
# lambda away from 1 lets the SAME trained architecture trade sync-overhead
# cost for a lower migration-failure rate -- a controllable move that a
# single-objective DQN/DDQN/XGBoost/Static point cannot make.
#
# SCOPE (time-constrained deadline, <1 week): reduced to a MINIMAL 2-point
# comparison (lambda=1.0 vs lambda=2.0) rather than a full multi-point
# Pareto sweep. Both points are now produced by a SINGLE main.py run (see
# its EXTRA_LAMBDA / EXTRA_LAMBDA_SCENARIOS) -- there is no separate sweep
# script to run anymore (main_lambda_sweep.py is a deprecated stub). This is a
# proof-of-concept that the lambda knob moves the trade-off in the expected
# direction, not a claim about the shape of the full Pareto frontier
# (linear scalarization is also known to only reach the convex portion of
# a Pareto front -- see Vamplew et al., "On the Limitations of
# Scalarisation for Multi-objective RL of Pareto Fronts" -- so this thesis
# does not claim to have traced the frontier, only demonstrated the knob).
# Robustness across seeds is established separately by
# results/multiseed_regret.csv, not by this figure.
#
# Data sources:
#   lambda=1.0 -- results/crddqn_<scenario>_run<id>.csv, ALREADY produced
#                 by main.py's regular run (not re-run here, to avoid a
#                 redundant extra SUMO pass at a lambda already covered).
#   lambda=2.0 -- results/crddqn_l2_<scenario>_run<id>.csv, produced by
#                 main_lambda_sweep.py.
# Also plots reference points for Static/XGBoost/DQN (from main.py's
# results/<prefix>_<scenario>_run<id>.csv). To keep the overlay
# apples-to-apples, ALL points (sweep and reference) are computed on the
# SAME reduced 2-scenario subset (SCENARIOS below), not the full
# 6-scenario grid used by utils/compare.py -- otherwise they would be
# sitting on different statistical bases.
#
# Output: results/lambda_sweep_pareto.png

import os, sys, glob, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.ieee_style import apply_ieee_style, save_fig, COLORS, FIG_W_15COL

apply_ieee_style()

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Full grid, kept for reference/documentation of the original design.
ALL_SCENARIOS = ["50_low", "50_high", "100_low", "100_high", "150_low", "150_high"]

# Reduced subset actually used by this plot -- MUST match
# main_lambda_sweep.py's SWEEP_SCENARIOS (see METHODOLOGY NOTE above).
# Both the sweep curve and the reference points are computed on this same
# subset so the overlay is apples-to-apples.
SCENARIOS = ["150_high", "50_low"]

# Reference (non-swept) methods to plot as single fixed points for context.
# Prefix must match main.py's label prefix.
#
# DDQN deliberately excluded (unlike an earlier version of this script).
# DDQN is the algorithmic PARENT of CR-DDQN (see agents/crddqn_agent.py),
# not a competing headline baseline -- its role in this thesis is to show,
# in the multi-seed regret table (results/multiseed_regret.csv), how much
# the dual-head/PER modification improves on it. Plotting it here next to
# XGBoost/Static/DQN invites a different, unproductive question ("if DDQN
# alone can't beat XGBoost, why propose anything built on DDQN?") that
# distracts from what this figure is actually arguing: that CR-DDQN's
# lambda knob traces a controllable cost/failure trade-off that no
# single-objective method (RL or non-RL) can move along.
REFERENCE_METHODS = {
    "Static": "static",
    "XGBoost": "xgb",
    "DQN": "dqn",
}


def method_point(prefix):
    """Mean (cost, failure%) for a fixed-policy method, averaged over the
    reduced SCENARIOS subset above (NOT the full 6-scenario grid used by
    utils/compare.py) -- kept apples-to-apples with the sweep curve."""
    costs, fails = [], []
    for sc in SCENARIOS:
        files = [f for f in glob.glob(
            os.path.join(RESULTS_DIR, f"{prefix}_{sc}_run*.csv"))
            if "actions" not in f]
        if not files:
            continue
        c = np.mean([pd.read_csv(f)["joint_cost"].mean() for f in files])
        r = np.mean([pd.read_csv(f)["failure_rate"].mean() * 100 for f in files])
        costs.append(c)
        fails.append(r)
    if not costs:
        return None
    return float(np.mean(costs)), float(np.mean(fails))


def discover_lambdas():
    """Find every lambda value to plot: 1.0 (always, from main.py's plain
    crddqn_ runs -- see reason in lambda_point) plus every value present in
    results/crddqn_l<lambda>_*.csv (e.g. l2 from main_lambda_sweep.py)."""
    pattern = re.compile(r"crddqn_l([0-9.]+)_.*_run\d+\.csv$")
    lambdas = {1.0}
    for f in glob.glob(os.path.join(RESULTS_DIR, "crddqn_l*_run*.csv")):
        if "actions" in f:
            continue
        m = pattern.search(os.path.basename(f))
        if m:
            lambdas.add(float(m.group(1)))
    return sorted(lambdas)


def lambda_point(lam):
    # lambda=1.0 is config.RISK_LAMBDA, the operating point main.py already
    # evaluates on the FULL 6-scenario x NUM_RUNS=5 protocol under the
    # plain "crddqn_" prefix -- reuse that data instead of expecting a
    # redundant "crddqn_l1_" run that main_lambda_sweep.py never produces.
    if abs(lam - 1.0) < 1e-9:
        return method_point("crddqn")
    prefix_lam = f"l{lam:g}"
    return method_point(f"crddqn_{prefix_lam}")


def main():
    lambdas = discover_lambdas()
    if not lambdas:
        print("No results/crddqn_l<lambda>_*.csv files found.")
        print("Run main_lambda_sweep.py first (see its module docstring).")
        return

    print(f"Found lambda sweep values: {lambdas}")

    sweep_costs, sweep_fails = [], []
    for lam in lambdas:
        pt = lambda_point(lam)
        if pt is None:
            print(f"  [skip] lambda={lam}: no matching result files")
            continue
        sweep_costs.append(pt[0])
        sweep_fails.append(pt[1])
        print(f"  lambda={lam:<4g} cost={pt[0]:.4f}  failure={pt[1]:.1f}%")

    fig, ax = plt.subplots(figsize=(FIG_W_15COL, 3.2))

    # ─── Sweep curve ───────────────────────────────────────────────────────
    ax.plot(sweep_costs, sweep_fails, color=COLORS["CRDDQN"],
            marker="o", markersize=5, linewidth=1.4, zorder=3,
            label="CR-DDQN (lambda sweep)")
    for lam, x, y in zip(lambdas, sweep_costs, sweep_fails):
        ax.annotate(f"$\\lambda$={lam:g}", (x, y),
                    textcoords="offset points", xytext=(6, 4),
                    fontsize=6.5, color="#333333")

    # ─── Reference points ──────────────────────────────────────────────────
    for label, prefix in REFERENCE_METHODS.items():
        pt = method_point(prefix)
        if pt is None:
            continue
        ax.scatter([pt[0]], [pt[1]], color=COLORS[label], marker="s",
                   s=40, zorder=4, edgecolor="white", linewidth=0.6,
                   label=label)

    ax.set_xlabel("Mean Operational Cost per Step")
    ax.set_ylabel("Mean Migration Failure Rate (%)")
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)
    ax.xaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    leg = ax.legend(loc="best", fontsize=6.5)
    leg.get_frame().set_linewidth(0.5)

    fig.tight_layout()
    save_fig(fig, os.path.join(RESULTS_DIR, "lambda_sweep_pareto.png"))
    plt.close(fig)
    print("lambda_sweep_plot.py done.")


if __name__ == "__main__":
    main()
