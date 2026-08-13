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

This project depends on SUMO, Mininet-WiFi, and Ryu, which must be installed separately
(see their respective installation guides). Python package dependencies are not yet pinned in
a `requirements.txt` — see the imports at the top of `main.py` and `config.py` for the core
libraries used (e.g. PyTorch, pandas, matplotlib, XGBoost).

## Running a simulation

```bash
python main.py
```

Training scripts can be run independently, e.g.:

```bash
python train_crddqn.py
```

## Status

This repository accompanies an ongoing master's thesis. Results and figures in `results/`
reflect the most recently completed simulation run.
