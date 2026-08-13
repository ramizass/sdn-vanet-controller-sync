# main_lambda_sweep_eval.py -- RISK_LAMBDA sweep SUMO evaluation (2026-07-11)
#
# Replaces the deprecated main_lambda_sweep.py (see that file's docstring).
# Evaluates one or more already-trained CR-DDQN "crddqn_l<lambda>_model.pth"
# checkpoints (produced by `utils/multi_seed.py --agents crddqn
# --risk-lambdas <values>`) through the SAME SUMO/Mininet-WiFi scenarios and
# metrics used by main.py, WITHOUT re-running Static/XGBoost/DQN/plain
# CR-DDQN (lambda=1.0's data already exists from main.py's regular run --
# see utils/lambda_sweep_plot.py's lambda_point()).
#
# Does NOT retrain anything. Prerequisite for each lambda value L:
#   1. python3 -m utils.multi_seed --seeds 10 --agents crddqn --risk-lambdas L
#   2. Copy the best seed to models/crddqn_l<L>_model.pth -- the multi_seed
#      run PRINTS the exact `cp` command to run (it does not copy the file
#      itself), e.g.:
#        cp models/crddqn_l2_seed5.pth models/crddqn_l2_model.pth
#
# Usage (from the project root, same way main.py is run):
#   sudo python3 main_lambda_sweep_eval.py --lambdas 2.0
#   sudo python3 main_lambda_sweep_eval.py --lambdas 0.5,2.0,4.0   # multiple
#
# Output: results/crddqn_l<lambda>_<vc>_<speed>_run<id>.csv, same schema as
# main.py's per-policy CSVs. utils/lambda_sweep_plot.py auto-discovers every
# lambda value present under this naming pattern -- no further wiring needed.

import argparse
import time
import random
import traci

from mininet.log import setLogLevel, info

from simulation.network_builder import create_network
from simulation.traci_manager import start_sumo, reset_density_maintenance
from simulation.synchronization import GLOBAL_STATE

from policies.crddqn_policy import CRDDQNPolicy

# Reuses main.py's per-policy simulation runner unchanged -- importing this
# does NOT trigger main.py's own run() (guarded by __name__ == '__main__').
from main import run_simulation

from config import *


def run(lambdas):

    info(f"*** Running Lambda Sweep Evaluation: {lambdas} ***\n")

    policies = []
    for lam in lambdas:
        tag = f"crddqn_l{lam:g}"
        model_path = f"models/{tag}_model.pth"
        policy = CRDDQNPolicy(risk_lambda=lam, model_path=model_path)
        policies.append((tag, policy))
        print(f"Loaded {model_path} at risk_lambda={lam:g}")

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

                    reset_density_maintenance()  # 2026-07-24 fix, see traci_manager.py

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
        help="Comma-separated RISK_LAMBDA values to evaluate, e.g. "
             "'2.0' or '0.5,2.0,4.0'. Each value L needs "
             "models/crddqn_l<L>_model.pth to already exist (see this "
             "file's module docstring for the two prerequisite steps)."
    )
    args = ap.parse_args()
    lambda_values = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]

    run(lambda_values)