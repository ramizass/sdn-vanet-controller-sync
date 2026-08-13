import csv
import os

import numpy as np
import torch
import matplotlib.pyplot as plt

from env.sdn_env import SDNVANETEnv
from agents.ddqn_agent import DDQNAgent
from utils.policy_audit import build_mc_table, greedy_mean_regret

from config import *


env = SDNVANETEnv()

agent = DDQNAgent(
    state_size=STATE_SIZE,
    action_size=ACTION_SIZE
)

# =========================
# GREEDY VALIDATION
# =========================
# Periodically evaluate the greedy (epsilon=0) policy on a fresh batch of
# random scenarios and keep the BEST checkpoint, instead of saving the final
# episode's weights. The training policy is non-stationary and the final
# episode can land on a noisy point in weight space where action-values are
# poorly separated (argmax then defaults to index 0 = tau=2, the dominated
# action). Best-checkpoint selection removes that final-noise artefact.

VAL_EVERY = 50    # validate every N episodes

# Best-checkpoint criterion: balanced mean regret across the 6 scenarios
# (see utils.policy_audit.greedy_mean_regret), NOT raw episodic return. Raw
# return is dominated by high-density episodes and biased model selection
# toward high-density competence, leaving low-density behaviour unstable.
MC_TABLE = build_mc_table()

best_regret = float("inf")
model_path = "models/ddqn_model.pth"

reward_history = []

avg_reward_history = []

loss_history = []

# =========================
# RESULT DIRECTORY
# =========================

RESULT_DIR = "results/ddqn"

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

    # Hard target update every TARGET_UPDATE episodes.
    # SOFT_UPDATE_TAU=0.005 was tried but with 500k total steps the target
    # network converges to the online network within the first episode (~138
    # steps), providing zero stabilisation benefit. Hard update every 10
    # episodes keeps the target meaningfully stale (1000 steps behind).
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

    # Window=100 gives a smoother trend line that clearly shows
    # convergence direction across 3000 episodes.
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

plt.title("DDQN Training Convergence")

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
# The BEST-validation checkpoint was already written to model_path during
# training. We deliberately do NOT overwrite it with the final-episode weights,
# which may be a noisier point in policy space. Fallback: if validation never
# improved on the init value (should not happen), persist the final weights.

if best_regret == float("inf"):
    os.makedirs("models", exist_ok=True)
    torch.save(agent.q_network.state_dict(), model_path)
    print(f"Model saved to: {model_path} (final weights, no validation)")
else:
    print(
        f"Best-checkpoint model retained at: {model_path} "
        f"(best mean_regret={best_regret:.1f}%)"
    )