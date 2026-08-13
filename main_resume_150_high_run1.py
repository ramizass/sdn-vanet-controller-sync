"""
main_resume_150_high_run1.py -- resume evaluation after the power outage.

Context: main.py's evaluation loop was interrupted mid-run during the
vc=150, label_speed="high", run_id=1 block (the LAST scenario in the
loop -- see main.py::run()'s nesting order: VEHICLE_COUNTS x
SPEED_CONFIG x NUM_RUNS x [static, xgb, dqn, crddqn]). Confirmed missing
from results/:

  - static_150_high_run1  -- COMPLETE (ran first in the policy order,
    finished before the outage). Not touched by this script.
  - xgb_150_high_run1     -- truncated at step 170/500 (34%). Re-run.
  - dqn_150_high_run1     -- never started (0 files). Re-run.
  - crddqn_150_high_run1  -- never started (0 files). Re-run.

This script re-runs ONLY those three policies for that one scenario,
reusing main.py's run_simulation() unchanged so the evaluation logic,
seeding, and CSV/PNG outputs are byte-for-byte identical to what a full
main.py run would have produced. It skips the 45 already-complete
combinations entirely, so it does not touch or overwrite them.

Run this exactly like main.py, from the sdn_vanet/ directory, with the
same environment (sudo, Mininet-WiFi, SUMO, Ryu controller running):

    sudo python3 main_resume_150_high_run1.py
"""

import time
import random
import traci

from mininet.log import setLogLevel, info

from simulation.network_builder import create_network

from simulation.traci_manager import (
    start_sumo,
    reset_speed_assignment,
    reset_density_maintenance,
)

from simulation.synchronization import GLOBAL_STATE

from policies.xgb_policy import XGBPolicy
from policies.dqn_policy import DQNPolicy
from policies.crddqn_policy import CRDDQNPolicy

from config import *

# main.py's run_simulation() is reused unchanged -- importing it here
# rather than copy-pasting keeps this script from silently drifting out
# of sync with the real evaluation logic.
from main import run_simulation


def run():

    info("*** Resuming interrupted evaluation: vc=150, high, run_id=1 ***\n")

    vc = 150
    label_speed = "high"
    vmin, vmax = SPEED_CONFIG[label_speed]
    run_id = 1

    # Only the three incomplete policies. static_150_high_run1 already
    # completed before the outage and is intentionally excluded.
    xgb_policy    = XGBPolicy()
    dqn_policy    = DQNPolicy()
    crddqn_policy = CRDDQNPolicy()

    policies_this_run = [
        (xgb_policy,    f"xgb_{vc}_{label_speed}_run{run_id}"),
        (dqn_policy,    f"dqn_{vc}_{label_speed}_run{run_id}"),
        (crddqn_policy, f"crddqn_{vc}_{label_speed}_run{run_id}"),
    ]

    for policy, label in policies_this_run:

        print(f"\n=== {label} ===\n")

        # Same block-design seeding as main.py::run() -- reseed to run_id
        # before every policy so this resumed run draws the identical
        # vehicle-speed / SUMO stochastic realisation the original
        # (interrupted) run_id=1 block would have used.
        random.seed(run_id)

        start_sumo(num_vehicles=vc, seed=run_id)

        reset_speed_assignment()
        reset_density_maintenance()

        net, stations = create_network(vc)

        GLOBAL_STATE['vehicle_controller_map'] = {}
        GLOBAL_STATE['last_sync_step'] = 0

        run_simulation(net, stations, policy, label, vmin, vmax, vc)

        traci.close()
        net.stop()

        import time as _time
        _time.sleep(3)

    info("*** Resume complete: xgb/dqn/crddqn 150_high_run1 regenerated ***\n")


if __name__ == '__main__':
    setLogLevel('info')
    run()
