# main_ensemble.py -- Ensemble evaluation for DQN / CR-DDQN (2026-07-11)
#
# Evaluates two ADDITIONAL policies -- Q-value-averaged ensembles built from
# the "SEHAT" (worst-case regret <= REGRET_MAX_PCT, see utils/multi_seed.py)
# seeds already produced by `python3 -m utils.multi_seed --seeds 10 --agents
# dqn,crddqn` -- through the SAME SUMO/Mininet-WiFi scenarios and metrics
# already used for Static/XGBoost/DQN/CR-DDQN in main.py.
#
# Does NOT retrain anything. Reuses main.py's create_network/start_sumo/
# run_simulation and existing models/{dqn,crddqn}_seed{s}.pth checkpoints.
#
# Prerequisite: main.py must have already been run at least once (SUMO map
# assets etc. are the same), and utils/multi_seed.py --seeds 10 --agents
# dqn,crddqn must have produced results/multiseed_regret.csv + the seed
# checkpoints in models/.
#
# Usage (from the project root, same way main.py is run):
#   sudo python3 main_ensemble.py
#
# Output: results/dqn_ensemble_<vc>_<speed>_run<id>.csv and
#         results/crddqn_ensemble_<vc>_<speed>_run<id>.csv, same schema as
#         main.py's per-policy CSVs (joint_cost, failure_rate, etc.) so they
#         can be read by the same kind of comparison script.

import time
import random
import traci

from mininet.log import setLogLevel, info

from simulation.network_builder import create_network
from simulation.traci_manager import start_sumo, reset_density_maintenance
from simulation.synchronization import GLOBAL_STATE

from policies.ensemble_policy import EnsemblePolicy

# Reuses main.py's per-policy simulation runner unchanged -- importing this
# does NOT trigger main.py's own run() (guarded by __name__ == '__main__').
from main import run_simulation

from config import *

# "SEHAT" seeds per results/multiseed_regret.csv's verdict column (worst-case
# regret <= REGRET_MAX_PCT, see utils/multi_seed.py). Hardcoded here from
# that CSV for simplicity -- if utils/multi_seed.py is re-run with different
# seeds, re-check the verdict column and update this list to match.
DQN_SEHAT_SEEDS    = [0, 2, 4, 8, 9]
CRDDQN_SEHAT_SEEDS = [2, 4, 5, 7, 9]


def run():

    info("*** Running Ensemble Evaluation ***\n")

    dqn_ensemble = EnsemblePolicy(
        "dqn", DQN_SEHAT_SEEDS, is_dual=False
    )
    crddqn_ensemble = EnsemblePolicy(
        "crddqn", CRDDQN_SEHAT_SEEDS, is_dual=True, risk_lambda=RISK_LAMBDA
    )

    for vc in VEHICLE_COUNTS:

        for label_speed, (vmin, vmax) in SPEED_CONFIG.items():

            for run_id in range(NUM_RUNS):

                policies_this_run = [
                    (dqn_ensemble,
                     f"dqn_ensemble_{vc}_{label_speed}_run{run_id}"),
                    (crddqn_ensemble,
                     f"crddqn_ensemble_{vc}_{label_speed}_run{run_id}"),
                ]

                for policy, label in policies_this_run:

                    print(f"\n=== {label} ===\n")

                    # Same block-design seeding as main.py's run() -- see
                    # that function's comment for why this matters (paired
                    # comparison across policies at the same run_id).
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
    run()
