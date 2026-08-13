# SDN-VANET Adaptive Synchronization with Deep Reinforcement Learning

Simulation code for a master's thesis on adaptive synchronization interval optimization in
Software-Defined Vehicular Networks (SDVN), using Deep Q-Network (DQN) and a
Cost-Risk Decomposed Double DQN (CR-DDQN) to dynamically select the inter-controller
synchronization interval under varying vehicular mobility.

## System Architecture

<img width="1497" height="998" alt="Diagram Tesis (4)" src="https://github.com/user-attachments/assets/10fdc8ac-9cfb-4493-b1e6-74d83ec95d3e" />


The system is organized into three layers. The **Application Layer** hosts the CR-DDQN
module: it collects a ten-dimensional state vector via REST API, passes it through shared
feature layers, and produces two value heads (`Q_cost` and `Q_risk`) that are combined for
action selection (the synchronization interval). The **Control Layer** runs two Ryu SDN
controllers (c1, c2), each with a local network view, synchronized through an East-West
interface, and communicating with the Application Layer via a Northbound API. The
**Infrastructure Layer** couples SUMO (vehicular mobility on a 6x6 Manhattan grid, Kraus
car-following model) with Mininet-WiFi (6 RSUs/access points split across two controller
domains), connected to the Control Layer via a Southbound API (OpenFlow).

## Overview

The simulation environment integrates:

- **SUMO** — vehicular mobility simulation
- **Mininet-WiFi** — wireless network emulation (RSU access points, 5GHz 802.11a)
- **Ryu** — SDN controller
- A custom Python **RL environment** modeling synchronization overhead, controller
  migration, migration failure, and operational cost

The goal is to minimize synchronization overhead, migration cost, and migration failure rate
while maintaining stable controller coordination, compared against a static (fixed-interval)
baseline, a supervised XGBoost predictor, and standard DQN.

## Project structure

```
sdn_vanet/
├── main.py                    # Main simulation entry point
├── train_dqn.py                # DQN training
├── train_ddqn.py               # DDQN training
├── train_crddqn.py             # CR-DDQN (proposed method) training
├── train_xgb.py                 # XGBoost baseline training
├── config.py                    # All simulation/training hyperparameters
├── agents/                      # RL agent implementations
├── models/                      # Neural network architectures / saved checkpoints
├── env/                          # RL environment (state, reward, transition dynamics)
├── simulation/                  # Network topology, mobility, controller migration logic
├── policies/                    # Baseline synchronization policies
├── utils/                        # Analysis, calibration, and plotting scripts
├── metrics/                      # Metric computation helpers
└── results/                      # CSV logs and generated figures
```

## Requirements

This project needs two kinds of dependencies: Python packages (pip-installable) and three
external simulators/frameworks that are **not** distributed via pip and must be installed
separately.

### 1. Python packages

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` covers PyTorch, pandas, matplotlib, scikit-learn, XGBoost, joblib, and
Ryu. It does **not** cover `traci`/`mininet`/`mn_wifi` — those come from the system-level
installs below.

### 2. SUMO (vehicular mobility)

Install via your OS package manager or from source — see
https://sumo.dlr.de/docs/Installing/index.html. After installing, set `SUMO_HOME` and add
its `tools/` directory to `PYTHONPATH` so `import traci` works:

```bash
export SUMO_HOME=/usr/share/sumo   # adjust to your install path
export PYTHONPATH="$SUMO_HOME/tools:$PYTHONPATH"
```

Add both lines to your `~/.bashrc` so they persist across terminal sessions.

### 3. Mininet-WiFi (wireless network emulation)

Must be installed from source via its own installer (not pip):

```bash
git clone https://github.com/intrig-unicamp/mininet-wifi
cd mininet-wifi
sudo util/install.sh -Wlnfv
```

This installs the `mininet` and `mn_wifi` Python modules system-wide (used by
`simulation/network_builder.py`).

### 4. Ryu (SDN controller)

Installed via `requirements.txt` above. **Known issue**: newer versions of `eventlet`
break Ryu's monkey-patching and cause `ryu-manager` to crash with a `RecursionError` on
startup — this is a widely reported compatibility issue between Ryu and `eventlet`, not
specific to this project, which is why `requirements.txt` pins `eventlet==0.30.2`. If you
still hit this error, downgrading eventlet further (e.g. `pip install eventlet==0.30.2
--force-reinstall`) is the usual fix.

## Running a simulation

There are two independent phases: **training** the RL agents (fast, no SUMO/Mininet-WiFi/Ryu
needed) and **evaluating** them in the full closed-loop simulation (`main.py`, which does need
all three running).

### Phase 1 — Train the RL agents

`train_dqn.py`, `train_ddqn.py`, `train_crddqn.py`, and `train_xgb.py` train against the
fast synthetic environment (`env/sdn_env.py`) directly in Python — no SUMO, Mininet-WiFi, or
Ryu required for this phase.

```bash
cd sdn_vanet
python3 train_dqn.py        # DQN baseline
python3 train_crddqn.py     # CR-DDQN (proposed method)
python3 train_xgb.py        # XGBoost baseline
```

For a full multi-seed training run (used for the thesis's checkpoint-selection audit):

```bash
python3 -m utils.multi_seed --seeds 10 --agents dqn,crddqn
```

Trained checkpoints are written to `models/`.

### Phase 2 — Start the Ryu SDN controllers

`main.py` connects to **two already-running** Ryu controller instances via
`RemoteController` (see `simulation/network_builder.py`) — it does not launch Ryu itself.
Open two separate terminals and start one controller instance per port:

```bash
# Terminal 1 — controller c1
ryu-manager --ofp-tcp-listen-port 6633 ryu.app.simple_switch_13

# Terminal 2 — controller c2
ryu-manager --ofp-tcp-listen-port 6634 ryu.app.simple_switch_13
```

Leave both running in the background for the entire duration of Phase 3.

### Phase 3 — Run the full closed-loop evaluation

With both Ryu controllers running, and `SUMO_HOME`/`PYTHONPATH` set as in the Requirements
section, run the main simulation in a **third terminal**. Mininet-WiFi needs root privileges
to create virtual network interfaces, so this must be run with `sudo` (use `sudo -E` to
preserve your Python virtualenv/PATH):

```bash
cd sdn_vanet
sudo -E python3 main.py
```

This evaluates all four methods (Single-τ, XGBoost, DQN, CR-DDQN) across the six configured
vehicle-density/mobility scenarios and writes fresh CSV logs and figures to `results/`.

After a run, clean up any leftover Mininet state before the next one:

```bash
sudo mn -c
```

## Status

This repository accompanies an ongoing master's thesis. Results and figures in `results/`
reflect the most recently completed simulation run.
