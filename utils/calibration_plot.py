# utils/calibration_plot.py
#
# IEEE-style figure + summary table for the alpha/beta/kappa/mu_mig
# calibration described in Bab 3 Section "Calibration of Migration
# Intensity Parameter" and recapped in Bab 4 Section "Calibration Summary:
# alpha, beta, kappa, and Migration Intensity".
#
# NO HARDCODED CALIBRATION NUMBERS: every value plotted/tabulated is read
# directly from results/calibration_alpha_beta_kappa.json ("recommended"
# entry: beta=0.5, kappa=0.07) and results/calibration_mu_mig.json (the
# fitted mu_mig(n) = MIG_INTENSITY * (n/100)^exponent power law). If either
# calibration is re-run and these JSON files change, this script picks up
# the new numbers automatically on the next run.
#
# Outputs:
#   results/calibration_cost_vs_tau.png   -- Fig: joint cost vs. tau per
#                                            vehicle density, minimum marked
#   results/calibration_mu_mig_fit.png    -- Fig: mu_mig observed vs. fitted
#                                            power-law curve (log-log)
#   results/calibration_summary_table.csv -- Table: density, tau*, cost,
#                                            margin vs. next-best tau

import os, sys, json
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

DENSITY_COLORS = {"50": "#1f77b4", "100": "#d62728", "150": "#2ca02c"}
ACTION_SPACE   = [2, 3, 5, 8, 10, 15]

with open(os.path.join(RESULTS_DIR, "calibration_alpha_beta_kappa.json")) as f:
    calib = json.load(f)

with open(os.path.join(RESULTS_DIR, "calibration_mu_mig.json")) as f:
    mig = json.load(f)

rec = calib["recommended"]
beta, kappa = rec["beta"], rec["kappa"]

# find the matching full entry (with per_density cost breakdown) in top10
# that corresponds to the recommended (beta, kappa) pair
entry = next(e for e in calib["top10"]
             if e["beta"] == beta and e["kappa"] == kappa)
per_density = entry["per_density"]

# ═══════════════════════════════════════════════════════════════════════
# Fig 1: Joint cost vs. tau, one line per vehicle density, minimum marked
# ═══════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(FIG_W_2COL, 3.0))

for density in ["50", "100", "150"]:
    d = per_density[density]
    taus = ACTION_SPACE
    costs = [d["costs"][str(t)] for t in taus]
    color = DENSITY_COLORS[density]
    ax.plot(taus, costs, color=color, marker="o", markersize=4.5,
            linewidth=1.4, label=f"n={density} vehicles", zorder=3)
    best_tau = d["best_tau"]
    best_cost = d["costs"][str(best_tau)]
    ax.scatter([best_tau], [best_cost], color=color, marker="*",
               s=110, zorder=4, edgecolor="black", linewidth=0.5)
    ax.annotate(rf"$\tau^*$={best_tau}", (best_tau, best_cost),
                textcoords="offset points", xytext=(6, 6),
                fontsize=6.5, color=color)

ax.set_xlabel(r"Synchronization Interval $\tau$ (steps)")
ax.set_ylabel(r"Predicted Joint Cost $C(\tau)$ (per step)")
ax.set_xticks(ACTION_SPACE)
ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)
ax.xaxis.grid(False)
ax.set_axisbelow(True)
ax.set_title(
    rf"Calibrated Cost Model $C(\tau)=\alpha/\tau+\beta\cdot\mu_{{mig}}(n)\cdot\kappa\cdot P(\tau)$"
    f"\n" + rf"($\beta$={beta}, $\kappa$={kappa})",
    fontsize=7.5)
leg = ax.legend(loc="upper left", fontsize=7)
leg.get_frame().set_linewidth(0.5)
fig.tight_layout()
save_fig(fig, os.path.join(RESULTS_DIR, "calibration_cost_vs_tau.png"))
plt.close(fig)

# ═══════════════════════════════════════════════════════════════════════
# Fig 2: mu_mig observed vs. fitted power law (log-log)
# ═══════════════════════════════════════════════════════════════════════
fit = mig["fit"]
MIG_INTENSITY, exponent = fit["MIG_INTENSITY"], fit["exponent"]

densities_obs = sorted(int(k) for k in mig["per_density"].keys())
mig_obs = [mig["per_density"][str(n)]["mid"] for n in densities_obs]

n_curve = np.linspace(40, 160, 100)
mig_fit_curve = MIG_INTENSITY * (n_curve / 100) ** exponent

fig, ax = plt.subplots(figsize=(FIG_W_2COL, 2.8))
ax.plot(n_curve, mig_fit_curve, color="#555555", linewidth=1.3,
        linestyle="--", zorder=2,
        label=rf"Fitted: $\mu_{{mig}}(n)={MIG_INTENSITY:.3f}\cdot(n/100)^{{{exponent:.3f}}}$")
ax.scatter(densities_obs, mig_obs, color="#d62728", marker="o", s=45,
           zorder=3, label="Observed (mean, 2 seeds)")
for n, m in zip(densities_obs, mig_obs):
    ax.annotate(f"{m:.3f}", (n, m), textcoords="offset points",
                xytext=(6, -8), fontsize=6.5)

ax.set_xlabel("Vehicle Density (vehicles)")
ax.set_ylabel(r"Migration Intensity $\mu_{mig}(n)$ (events/step)")
ax.set_xticks(densities_obs)
ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, zorder=0)
ax.xaxis.grid(False)
ax.set_axisbelow(True)
leg = ax.legend(loc="upper left", fontsize=7)
leg.get_frame().set_linewidth(0.5)
fig.tight_layout()
save_fig(fig, os.path.join(RESULTS_DIR, "calibration_mu_mig_fit.png"))
plt.close(fig)

# ═══════════════════════════════════════════════════════════════════════
# Table: Final alpha/beta/kappa calibration result
# ═══════════════════════════════════════════════════════════════════════
rows = []
for density in ["50", "100", "150"]:
    d = per_density[density]
    best_tau = d["best_tau"]
    best_cost = d["costs"][str(best_tau)]
    other_costs = sorted(v for k, v in d["costs"].items() if int(k) != best_tau)
    next_best = other_costs[0]
    margin = next_best - best_cost
    rows.append({
        "Density (vehicles)": density,
        "Predicted tau*": best_tau,
        "Cost at tau*": round(best_cost, 4),
        "Margin vs. next-best": round(margin, 4),
    })

table_df = pd.DataFrame(rows)
table_df.to_csv(os.path.join(RESULTS_DIR, "calibration_summary_table.csv"), index=False)
print(table_df.to_string(index=False))
print("calibration_plot.py done.")
