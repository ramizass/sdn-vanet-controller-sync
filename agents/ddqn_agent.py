# agents/ddqn_agent.py

import random
from collections import deque
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

from models.q_network import QNetwork

from agents.replay_buffer import ReplayBuffer

from config import *


class DDQNAgent:

    def __init__(
        self,
        state_size,
        action_size
    ):

        self.state_size = state_size

        self.action_size = action_size

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        # =========================
        # NETWORKS
        # =========================

        self.q_network = QNetwork(
            state_size,
            action_size
        ).to(self.device)

        self.target_network = QNetwork(
            state_size,
            action_size
        ).to(self.device)

        self.update_target_network()

        # =========================
        # OPTIMIZER
        # =========================

        self.optimizer = optim.Adam(
            self.q_network.parameters(),
            lr=LEARNING_RATE
        )

        # =========================
        # REPLAY BUFFER
        # =========================

        self.memory = ReplayBuffer(
            BUFFER_SIZE
        )

        # =========================
        # RL PARAMETERS
        # =========================

        self.gamma = GAMMA

        self.epsilon = EPSILON_START

        self.epsilon_min = EPSILON_MIN

        self.epsilon_decay = EPSILON_DECAY

        # =========================
        # N-STEP RETURNS
        # =========================
        # Accumulate N_STEP transitions, then store one n-step transition in the
        # replay buffer. The bootstrap discount becomes gamma^N_STEP (gamma_n),
        # because the stored reward is already the n-step discounted sum.
        self.n_step = N_STEP
        self.n_step_buffer = deque(maxlen=N_STEP)
        self.gamma_n = GAMMA ** N_STEP

        # Last training-step loss (Huber), exposed for convergence logging
        # (see utils/multi_seed.py) -- mirrors CRDDQNAgent's last_loss_cost/
        # last_loss_risk. None until the first train_step() actually runs
        # (i.e. once len(memory) >= BATCH_SIZE).
        self.last_loss = None

    def remember(self, state, action, reward, next_state, done):
        """Push a transition, converting the stream into n-step transitions."""
        self.n_step_buffer.append((state, action, reward, next_state, done))

        # Not enough transitions yet and episode still running: wait.
        if len(self.n_step_buffer) < self.n_step and not done:
            return

        if done:
            # Flush every remaining start position up to the terminal step.
            while len(self.n_step_buffer) > 0:
                R, n_state, n_done = self._n_step_return()
                s0, a0 = self.n_step_buffer[0][0], self.n_step_buffer[0][1]
                self.memory.push(s0, a0, R, n_state, n_done)
                self.n_step_buffer.popleft()
        else:
            # Full window: store the n-step transition for the oldest element.
            # The oldest element is dropped automatically (deque maxlen) on the
            # next append, so each transition is stored exactly once.
            R, n_state, n_done = self._n_step_return()
            s0, a0 = self.n_step_buffer[0][0], self.n_step_buffer[0][1]
            self.memory.push(s0, a0, R, n_state, n_done)

    def _n_step_return(self):
        """Discounted reward sum over the current window, stopping at any done."""
        R = 0.0
        n_state, n_done = self.n_step_buffer[-1][3], self.n_step_buffer[-1][4]
        for i, (_s, _a, r, ns, dn) in enumerate(self.n_step_buffer):
            R += (self.gamma ** i) * r
            if dn:
                n_state, n_done = ns, dn
                break
        return R, n_state, n_done

    def update_target_network(self, tau=1.0):
        """
        tau=1.0  → hard copy (used at init)
        tau<1.0  → Polyak soft update: θ⁻ ← tau·θ + (1-tau)·θ⁻
        Soft updates break the feedback loop where DDQN's online network
        biased toward short intervals corrupts its own Bellman targets.
        """
        if tau == 1.0:
            self.target_network.load_state_dict(
                self.q_network.state_dict()
            )
        else:
            for t_param, o_param in zip(
                self.target_network.parameters(),
                self.q_network.parameters()
            ):
                t_param.data.copy_(
                    tau * o_param.data + (1.0 - tau) * t_param.data
                )

    def select_action(
        self,
        state
    ):

        # epsilon-greedy

        if random.random() < self.epsilon:

            return random.randrange(
                self.action_size
            )

        state_tensor = torch.FloatTensor(
            state
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():

            q_values = self.q_network(
                state_tensor
            )

        action = torch.argmax(
            q_values
        ).item()

        return action

    def train_step(self):

        if len(self.memory) < BATCH_SIZE:
            return

        states, actions, rewards, next_states, dones = \
            self.memory.sample(BATCH_SIZE)

        # =========================
        # TENSORS
        # =========================

        states = torch.FloatTensor(
            np.array(states)
        ).to(self.device)

        actions = torch.LongTensor(
            actions
        ).unsqueeze(1).to(self.device)

        rewards = torch.FloatTensor(
            rewards
        ).unsqueeze(1).to(self.device)

        next_states = torch.FloatTensor(
            np.array(next_states)
        ).to(self.device)

        dones = torch.FloatTensor(
            dones
        ).unsqueeze(1).to(self.device)

        # =========================
        # CURRENT Q
        # =========================

        current_q = self.q_network(
            states
        ).gather(1, actions)

        # =========================
        # DDQN TARGET
        # =========================

        next_actions = self.q_network(
            next_states
        ).argmax(
            dim=1,
            keepdim=True
        )

        next_q = self.target_network(
            next_states
        ).gather(
            1,
            next_actions
        )

        # gamma_n = gamma^N_STEP: the stored reward is already the n-step
        # discounted sum, so the bootstrap is discounted by gamma^n.
        target_q = rewards + (
            self.gamma_n
            * next_q
            * (1 - dones)
        )

        # =========================
        # LOSS
        # =========================
        # Huber loss (SmoothL1) is more robust than MSE when migration
        # failures produce occasional large cost spikes.  MSE squares
        # the error, letting those outliers dominate gradient updates
        # and destabilise the Q-network during early exploration.

        loss = nn.SmoothL1Loss()(
            current_q,
            target_q.detach()
        )

        # Exposed for diagnostic logging (utils/multi_seed.py) so training
        # convergence (or lack of it) can actually be observed, instead of
        # only inferred from the reward curve.
        self.last_loss = loss.item()

        # =========================
        # BACKPROP
        # =========================

        self.optimizer.zero_grad()

        loss.backward()

        # =========================
        # GRADIENT CLIPPING
        # =========================
        # The reward is dominated by rare, large migration-failure penalties
        # (beta * n_fail = 1.5 per failure) relative to the per-step sync reward
        # (alpha/tau / 5 ~ 0.004-0.03), a 50-375x magnitude gap. On failure
        # steps the TD error spikes, producing large weight updates that
        # destabilise the Q-network and leave action-values poorly separated
        # (argmax then ties to index 0 = tau=2, the dominated action). Clipping
        # the global gradient norm to 10.0 bounds each update and is a standard
        # DRL stabiliser (Mnih et al. 2015). Applied identically to DQN for a
        # fair comparison.
        torch.nn.utils.clip_grad_norm_(
            self.q_network.parameters(),
            max_norm=10.0
        )

        self.optimizer.step()

        # =========================
        # EPSILON DECAY
        # =========================

        if self.epsilon > self.epsilon_min:

            self.epsilon *= self.epsilon_decay