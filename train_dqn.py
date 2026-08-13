import csv
import os

import numpy as np
import torch
import matplotlib.pyplot as plt

from env.sdn_env import SDNVANETEnv
from utils.policy_audit import build_mc_table, greedy_mean_regret

from config import *
from agents.dqn_agent import DQNAgent


env = SDNVANETEnv()

agent = DQNAgent(
    state_size=STATE_SIZE,
    action_size=ACTION_SIZE
)

# =========================
# GREEDY VALIDATION
# =========================
# Identical best-checkpoint scheme to train_ddqn.py (fair comparison):
# periodically evaluate the greedy policy and keep the best model rather than
# the final-episode weights.

VAL_EVERY = 50

# Best-checkpoint criterion: balanced mean regret across the 6 scenarios
# (identical to the DDQN trainer), NOT raw episodic return.
MC_TABLE = build_mc_table()

best_regret = float("inf")
model_path = "models/dqn_model.pth"

reward_history = []

avg_reward_history = []

loss_history = []

# =========================
# RESULT DIRECTORY
# =========================

RESULT_DIR = "results/dqn"

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)

csv_path = os.path.join(
    RESULT_DIR,
    "training_log.csv"
)

# =========================
# CSV HEADER
# =========================

with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "episode",
        "reward",
        "avg_reward",
        "epsilon"
    ])

# =========================
# TRAINING LOOP
# =========================

for episode in range(EPISODES):

    state = env.reset()

    total_reward = 0

    for step in range(MAX_STEPS):

        action = agent.select_action(state)

        next_state, reward, done, info = env.step(action)

        agent.remember(
            state,
            action,
            reward,
            next_state,
            done
        )

        agent.train_step()

        state = next_state

        total_reward += reward

        if done:
            break

    # target network update
    if episode % TARGET_UPDATE == 0:

        agent.update_target_network()

    # ---- regret-based validation + best checkpoint ----
    if episode % VAL_EVERY == 0:
        reg = greedy_mean_regret(agent.q_network, MC_TABLE)
        if reg < best_regret:
            best_regret = reg
            os.makedirs("models", exist_ok=True)
            torch.save(agent.q_network.state_dict(), model_path)
            print(
                f"  [val] episode {episode} | "
                f"mean_regret={reg:.1f}% | NEW BEST -> saved {model_path}"
            )

    reward_history.append(total_reward)

    avg_reward = np.mean(
        reward_history[-100:]
    )

    avg_reward_history.append(avg_reward)

    # =========================
    # CSV LOGGING
    # =========================

    with open(csv_path, "a", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            episode,
            total_reward,
            avg_reward,
            agent.epsilon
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

plt.plot(
    reward_history,
    alpha=0.4,
    label="Reward"
)

plt.plot(
    avg_reward_history,
    linewidth=2,
    label="Moving Average (100)"
)

plt.xlabel("Episode")

plt.ylabel("Reward")

plt.title("DQN Training Convergence")

plt.legend()

plt.grid(True)

plot_path = os.path.join(
    RESULT_DIR,
    "reward_plot.png"
)

plt.savefig(plot_path)

print()

print("Training Finished")

print(f"CSV saved to: {csv_path}")

print(f"Plot saved to: {plot_path}")


# =========================
# SAVE MODEL
# =========================
# Best-validation checkpoint already saved during training; do not overwrite
# with final-episode weights. Fallback only if validation never improved.

if best_regret == float("inf"):
    os.makedirs("models", exist_ok=True)
    torch.save(agent.q_network.state_dict(), model_path)
    print(f"Model saved to: {model_path} (final weights, no validation)")
else:
    print(
        f"Best-checkpoint model retained at: {model_path} "
        f"(best mean_regret={best_regret:.1f}%)"
    )