# agents/dqn_agent.py

import random
from collections import deque
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

from models.q_network import QNetwork

from agents.replay_buffer import ReplayBuffer

from config import *


class DQNAgent:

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
        # N-STEP RETURNS (identical scheme to the DDQN agent)
        # =========================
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

        if len(self.n_step_buffer) < self.n_step and not done:
            return

        if done:
            while len(self.n_step_buffer) > 0:
                R, n_state, n_done = self._n_step_return()
                s0, a0 = self.n_step_buffer[0][0], self.n_step_buffer[0][1]
                self.memory.push(s0, a0, R, n_state, n_done)
                self.n_step_buffer.popleft()
        else:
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

    def update_target_network(self):

        self.target_network.load_state_dict(
            self.q_network.state_dict()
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
        # DQN TARGET
        # =========================

        next_q = self.target_network(
            next_states
        ).max(
            dim=1,
            keepdim=True
        )[0]

        # gamma_n = gamma^N_STEP (stored reward is the n-step discounted sum).
        target_q = rewards + (
            self.gamma_n
            * next_q
            * (1 - dones)
        )

        # =========================
        # LOSS
        # =========================
        # Huber loss (SmoothL1) is more robust than MSE when migration
        # failures produce occasional large cost spikes.

        loss = nn.SmoothL1Loss()(
            current_q,
            target_q.detach()
        )

        # Exposed for diagnostic logging (utils/multi_seed.py) so training
        # convergence (or lack of it) can actually be observed, instead of
        # only inferred from the reward curve. Recorded before backward()
        # purely for readability -- .item() detaches, so this has no effect
        # on the graph/gradients either way.
        self.last_loss = loss.item()

        # =========================
        # BACKPROP
        # =========================

        self.optimizer.zero_grad()

        loss.backward()

        # =========================
        # GRADIENT CLIPPING
        # =========================
        # Identical stabiliser to the DDQN agent (fair comparison): bound the
        # global gradient norm to 10.0 so rare large failure-penalty TD errors
        # cannot produce destabilising weight updates. Standard practice
        # (Mnih et al. 2015).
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