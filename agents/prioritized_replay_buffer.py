# agents/prioritized_replay_buffer.py
#
# Proportional Prioritized Experience Replay (Schaul et al., 2016), used by
# CRDDQNAgent (agents/crddqn_agent.py).
#
# Motivation: migration-failure transitions are rare (mu_mig ~ 0.02-0.16 per
# step) but carry most of the learning signal for the risk head. Uniform
# replay sampling (agents/replay_buffer.py, used by DQN/DDQN) treats every
# transition equally, so the risk head sees the same overwhelming majority
# of zero-failure transitions the cost head does. PER resamples
# high-TD-error transitions -- disproportionately the rare failure spikes --
# more often, without changing the reward or the environment.

import numpy as np

from agents.sum_tree import SumTree


class PrioritizedReplayBuffer:

    def __init__(self, capacity, alpha=0.6, beta_start=0.4,
                 beta_frames=100000, eps=1e-3):

        self.tree = SumTree(capacity)
        self.capacity = capacity

        self.alpha = alpha            # 0 = uniform sampling, 1 = fully greedy by |TD-error|
        self.beta_start = beta_start  # importance-sampling correction, annealed to 1.0
        self.beta_frames = beta_frames
        self.eps = eps                # floor so zero-TD-error transitions are still sampleable

        self.frame = 1
        self.max_priority = 1.0       # new transitions get max priority (sampled at least once)

    def push(self, state, action, reward_cost, reward_risk, next_state, done):
        data = (state, action, reward_cost, reward_risk, next_state, done)
        self.tree.add(self.max_priority ** self.alpha, data)

    def _beta(self):
        b = self.beta_start + (1.0 - self.beta_start) * (self.frame / self.beta_frames)
        return min(1.0, b)

    def sample(self, batch_size):
        batch, idxs, priorities = [], [], []

        segment = self.tree.total() / batch_size

        for i in range(batch_size):
            a, b = segment * i, segment * (i + 1)
            s = np.random.uniform(a, b)
            idx, priority, data = self.tree.get(s)

            batch.append(data)
            idxs.append(idx)
            priorities.append(priority)

        self.frame += 1
        beta = self._beta()

        probs = np.array(priorities) / self.tree.total()
        n = len(self.tree)
        weights = (n * probs) ** (-beta)
        weights /= weights.max()   # normalise so max IS weight = 1 (stabilises updates)

        states, actions, rewards_cost, rewards_risk, next_states, dones = zip(*batch)

        return (
            states, actions, rewards_cost, rewards_risk, next_states, dones,
            idxs, weights.astype(np.float32)
        )

    def update_priorities(self, idxs, td_errors):
        for idx, td in zip(idxs, td_errors):
            priority = (abs(float(td)) + self.eps) ** self.alpha
            self.max_priority = max(self.max_priority, priority)
            self.tree.update(idx, priority)

    def __len__(self):
        return len(self.tree)
