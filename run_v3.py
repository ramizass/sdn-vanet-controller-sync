"""v3 evaluation runner (headless association shim).
usage: run_v3.py <v3_dir> <policy> <scenario> <run_id> [label]
policy: static<tau> | rule<a_min>_<tau_max> | xgb | dqn | ddqn | crddqn<lam>   (model path via env MP)
scenario: 50_low ... 150_high | D1 | D2 | D3"""
import sys, os, random, pickle
os.chdir(sys.argv[1]); sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shim'))
import numpy as np
import traci
from simulation.network_builder import create_network
from simulation.traci_manager import (start_sumo, reset_speed_assignment, reset_density_maintenance,
                                      seed_mobility, reset_station_mapping)
from metrics.cost import seed_failures
from main_v3 import run_simulation_v3, Policy
from config import STATE_SIZE, ACTION_SIZE
pol, scen, run_id = sys.argv[2], sys.argv[3], int(sys.argv[4])
label = sys.argv[5] if len(sys.argv) > 5 else f"{pol}_{scen}_run{run_id}"
mp = os.environ.get('MP')
if pol.startswith('static'):
    policy = Policy('static', tau=int(pol[6:]))
elif pol.startswith('rule'):
    a, t = pol[4:].split('_'); policy = Policy('rule', a_min=int(a), tau_max=int(t))
elif pol == 'xgb':
    policy = Policy('xgb', xgb=pickle.load(open(mp or 'models/xgb_v3.pkl', 'rb')))
else:
    import torch
    torch.set_num_threads(1)
    if pol.startswith('crddqn'):
        from models.dual_q_network import DualQNetwork
        net = DualQNetwork(STATE_SIZE, ACTION_SIZE); lam = float(pol[6:])
    else:
        from models.q_network import QNetwork
        net = QNetwork(STATE_SIZE, ACTION_SIZE); lam = 1.0
    net.load_state_dict(torch.load(mp, map_location='cpu')); net.eval()
    policy = Policy('rl', net=net, lam=lam)
n0 = 50 if scen.startswith(('D1', 'D3')) else (100 if scen.startswith('D2') else int(scen.split('_')[0]))
random.seed(run_id); np.random.seed(run_id)
seed_mobility(run_id); seed_failures(100000 + run_id)
start_sumo(num_vehicles=150, seed=run_id, collision_output=f"results/collisions/{label}.xml")
reset_speed_assignment(); reset_density_maintenance()
net_, stations = create_network(150 + 20)
reset_station_mapping(stations)
st = run_simulation_v3(net_, stations, policy, label, scen)
traci.close()
print("done", label, st)
