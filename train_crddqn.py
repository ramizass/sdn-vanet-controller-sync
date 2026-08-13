# train_crddqn.py — Cost-Risk Decomposed Double DQN training.
#
# Proposed algorithmic modification of this thesis (see agents/crddqn_agent.py
# for the full motivation). Mirrors train_ddqn.py's training loop exactly
# (same EPISODES/MAX_STEPS/TARGET_UPDATE/regret-based checkpoint selection)
# so any difference in the final result is attributable to the algorithm,
# not to a different training recipe.
#
# The only structural difference from train_ddqn.py: the environment's
# scalar reward is decomposed into two channels before being stored,
#   reward_cost = -(ALPHA / tau) / 5.0
#   reward_risk = -(BETA * n_fail) / 5.0
# using the same ALPHA/BETA/joint-cost decomposition already used by
# metrics/cost.py::compute_joint_cost, so reward_cost + reward_risk equals
# EXACTLY the scalar reward DQN/DDQN train on (verified: env.step()'s
# `reward` field and `info['sync_interval']`/`info['failures_this_step']`
# are used here only to recompute the same two terms, not a new formula).

import csv
import os

import numpy as np
import torch
import matplotlib.pyplot as plt

from env.sdn_env import SDNVANETEnv
from agents.crddqn_agent import CRDDQNAgent
from utils.policy_audit import build_mc_table, greedy_mean_regret_dual

from config import *


env = SDNVANETEnv()

agent = CRDDQNAgent(
    state_size=STATE_SIZE,
    action_size=ACTION_SIZE,
    risk_lambda=RISK_LAMBDA
)

# =========================
# GREEDY VALIDATION (identical criterion to train_ddqn.py, adapted for the
# dual-head network via greedy_mean_regret_dual)
# =========================

VAL_EVERY = 50

# FIX (2026-07-13): score checkpoints against a RISK_LAMBDA-weighted MC
# table, not the unweighted (lambda=1) default. Without this, best-checkpoint
# selection below rewards whichever snapshot's actions land closest to the
# UNWEIGHTED cost-optimal tau (tau=15 in most regimes, see config.py), even
# though CR-DDQN's decision policy actually combines Q_cost + RISK_LAMBDA *
# Q_risk -- so any real risk-averse deviation was being scored as "regret"
# and discarded. See memory/project_sdn_vanet_checkpoint_selection_bias.md.
MC_TABLE = build_mc_table(risk_lambda=RISK_LAMBDA)

best_regret = float("inf")
model_path = "models/crddqn_model.pth"

reward_history = []
avg_reward_history = []

# =========================
# RESULT DIRECTORY
# =========================

RESULT_DIR = "results/crddqn"
os.makedirs(RESULT_DIR, exist_ok=True)

csv_path = os.path.join(RESULT_DIR, "training_log.csv")

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "episode", "reward", "avg_reward", "epsilon",
        "loss_cost", "loss_risk"
    ])

# =========================
# TRAINING LOOP
# =========================

for episode in range(EPISODES):

    state = env.reset()
    total_reward = 0

    # Per-episode mean of the two heads' Huber loss (see agents/crddqn_
    # agent.py's RISK_LOSS_WEIGHT comment). Logged so an imbalance between
    # loss_cost and loss_risk -- the exact failure mode RISK_LOSS_WEIGHT is
    # meant to prevent -- is directly visible instead of only inferred from
    # a noisier reward curve.
    episode_loss_cost = []
    episode_loss_risk = []

    for step in range(MAX_STEPS):

        action = agent.select_action(state)

        next_state, reward, done, info = env.step(action)

        # Decompose the scalar joint-cost reward into its two additive
        # components using the same ALPHA/BETA terms compute_joint_cost()
        # uses. reward_cost + reward_risk == reward (the scalar DQN/DDQN
        # train on) by construction -- CR-DDQN sees no new information,
        # only the same signal split across two heads.
        reward_cost = -(ALPHA / info["sync_interval"]) / 5.0
        reward_risk = -(BETA * info["failures_this_step"]) / 5.0

        agent.remember(
            state,
            action,
            reward_cost,
            reward_risk,
            next_state,
            done
        )

        agent.train_step()

        # NOTE (2026-07-11): was `if hasattr(agent, "last_loss_cost")`, which
        # broke once agents/crddqn_agent.py's __init__ started pre-setting
        # last_loss_cost/last_loss_risk to None (added for utils/multi_seed.py's
        # convergence logging) -- hasattr() is then True from step 0 even
        # though the value is still None until the replay buffer reaches
        # BATCH_SIZE, so episode_loss_cost filled with None and np.mean()
        # crashed on None + None. Check the value itself instead.
        if agent.last_loss_cost is not None:
            episode_loss_cost.append(agent.last_loss_cost)
            episode_loss_risk.append(agent.last_loss_risk)

        state = next_state
        total_reward += reward

        if done:
            break

    # Hard target update every TARGET_UPDATE episodes (identical to DQN/DDQN).
    if episode % TARGET_UPDATE == 0:
        agent.update_target_network()

    # ---- regret-based validation + best checkpoint ----
    if episode % VAL_EVERY == 0:
        reg = greedy_mean_regret_dual(agent.q_network, MC_TABLE, agent.risk_lambda)
        if reg < best_regret:
            best_regret = reg
            os.makedirs("models", exist_ok=True)
            torch.save(agent.q_network.state_dict(), model_path)
            print(
                f"  [val] episode {episode} | "
                f"mean_regret={reg:.1f}% | NEW BEST -> saved {model_path}"
            )

    reward_history.append(total_reward)

    avg_reward = np.mean(reward_history[-100:])
    avg_reward_history.append(avg_reward)

    mean_loss_cost = float(np.mean(episode_loss_cost)) if episode_loss_cost else 0.0
    mean_loss_risk = float(np.mean(episode_loss_risk)) if episode_loss_risk else 0.0

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            episode, total_reward, avg_reward, agent.epsilon,
            mean_loss_cost, mean_loss_risk
        ])

    print(
        f"Episode {episode} | "
        f"Reward={total_reward:.2f} | "
        f"Avg={avg_reward:.2f} | "
        f"Epsilon={agent.epsilon:.3f}"
    )

# =========================
# PLOT REWARD
# =========================

plt.figure(figsize=(10, 5))
plt.plot(reward_history, alpha=0.4, label="Reward")
plt.plot(avg_reward_history, linewidth=2, label="Moving Average (100)")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("CR-DDQN Training Convergence")
plt.legend()
plt.grid(True)

plot_path = os.path.join(RESULT_DIR, "reward_plot.png")
plt.savefig(plot_path)

print()
print("Training Finished")
print(f"CSV saved to: {csv_path}")
print(f"Plot saved to: {plot_path}")

# =========================
# SAVE MODEL
# =========================

if best_regret == float("inf"):
    os.makedirs("models", exist_ok=True)
    torch.save(agent.q_network.state_dict(), model_path)
    print(f"Model saved to: {model_path} (final weights, no validation)")
else:
    print(
        f"Best-checkpoint model retained at: {model_path} "
        f"(best mean_regret={best_regret:.1f}%)"
    )