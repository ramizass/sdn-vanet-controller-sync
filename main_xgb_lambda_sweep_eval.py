# main_xgb_lambda_sweep_eval.py -- XGBoost risk-weighted-label sweep SUMO
# evaluation (2026-08-01)
#
# Companion to main_lambda_sweep_eval.py (which does the same thing for
# CR-DDQN checkpoints at different RISK_LAMBDA). This script evaluates one
# or more already-trained "xgb_l<risk_lambda>_model.pkl" checkpoints
# (produced by `train_xgb.py --risk-lambda <value>`) through the SAME
# SUMO/Mininet-WiFi scenarios and metrics used by main.py, WITHOUT
# re-running Static/DQN/CR-DDQN or the headline XGBoost (risk_lambda=1.0,
# models/xgb_model.pkl -- untouched, already evaluated by main.py).
#
# Purpose: the headline XGBoost baseline is Monte-Carlo-labelled at
# risk_lambda=1.0 (unweighted joint_cost), the SAME weighting the reported
# joint_cost metric uses -- see train_xgb.py's module docstring and
# compute_empirical_optimal_tau()'s risk_lambda comment. This means the
# headline cost/failure comparison structurally favours XGBoost: it was
# supervised-distilled to directly approximate the argmin of the exact
# metric being reported, while CR-DDQN (risk_lambda=2.0) targets a
# differently-weighted objective. This script answers the narrower,
# same-objective question: "if XGBoost's labels are also weighted by
# risk_lambda=2.0 (matching a deployed CR-DDQN checkpoint), does XGBoost
# still win?" -- NOT a claim that the risk_lambda=1.0 headline comparison
# was invalid; it stays as the primary reported baseline.
#
# Does NOT retrain anything. Prerequisite for each risk_lambda value L:
#   python3 train_xgb.py --risk-lambda L
#   (writes models/xgb_l<L>_model.pkl; takes a few minutes, pure
#   Python/NumPy MC labelling + XGBoost fit -- no SUMO/Mininet-WiFi and no
#   GPU training loop, so this is far cheaper than a CR-DDQN multi-seed
#   training run.)
#
# Usage (from the project root, same way main.py is run):
#   sudo python3 main_xgb_lambda_sweep_eval.py --lambdas 2.0
#   sudo python3 main_xgb_lambda_sweep_eval.py --lambdas 0.7,2.0   # multiple
#
# Output: results/xgb_l<lambda>_<vc>_<speed>_run<id>.csv, same schema as
# main.py's per-policy CSVs. Consumed the same way lambda_sensitivity_final.py
# / lambda_sweep_plot.py already consume crddqn_l<lambda>_*.csv -- add a
# matching XGB_LAMBDA_SOURCES entry there if/when a comparison chart is
# needed.

import argparse
import os
import time
import random
import traci

from mininet.log import setLogLevel, info

from simulation.network_builder import create_network
from simulation.traci_manager import start_sumo, reset_density_maintenance
from simulation.synchronization import GLOBAL_STATE

from policies.xgb_policy import XGBPolicy

# Reuses main.py's per-policy simulation runner unchanged -- importing this
# does NOT trigger main.py's own run() (guarded by __name__ == '__main__').
from main import run_simulation

from config import *


def run(lambdas):

    info(f"*** Running XGBoost Risk-Weighted-Label Sweep Evaluation: {lambdas} ***\n")

    policies = []
    for lam in lambdas:
        tag = f"xgb_l{lam:g}"
        model_path = f"models/{tag}_model.pkl"
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"{model_path} not found. Run "
                f"`python3 train_xgb.py --risk-lambda {lam:g}` first."
            )
        policy = XGBPolicy(model_path=model_path)
        policies.append((tag, policy))
        print(f"Loaded {model_path}")

    for vc in VEHICLE_COUNTS:

        for label_speed, (vmin, vmax) in SPEED_CONFIG.items():

            for run_id in range(NUM_RUNS):

                policies_this_run = [
                    (policy, f"{tag}_{vc}_{label_speed}_run{run_id}")
                    for tag, policy in policies
                ]

                for policy, label in policies_this_run:

                    print(f"\n=== {label} ===\n")

                    # Same block-design seeding as main.py's run() -- see
                    # that function's comment for why this matters.
                    random.seed(run_id)

                    start_sumo(num_vehicles=vc, seed=run_id)

                    reset_density_maintenance()

                    net, stations = create_network(vc)

                    GLOBAL_STATE['vehicle_controller_map'] = {}
                    GLOBAL_STATE['last_sync_step'] = 0

                    run_simulation(
                        net, stations, policy, label, vmin, vmax, vc
                    )

                    traci.close()
                    net.stop()

                    time.sleep(3)


if __name__ == '__main__':
    setLogLevel('info')

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lambdas", type=str, required=True,
        help="Comma-separated risk_lambda label-weighting values to "
             "evaluate, e.g. '2.0' or '0.7,2.0'. Each value L needs "
             "models/xgb_l<L>_model.pkl to already exist (see this file's "
             "module docstring)."
    )
    args = ap.parse_args()
    lambda_values = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]

    run(lambda_values)
