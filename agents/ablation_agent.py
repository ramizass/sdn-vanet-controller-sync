# agents/ablation_agent.py
#
# [exp 2026-12] Ablation agent for the IEEE Access revision (review R38/R51).
#
# CR-DDQN differs from DDQN in two separable components:
#   (a) two value heads (cost, risk) with a shared bootstrap action chosen
#       from Q_cost + lambda*Q_risk and a weighted two-head loss;
#   (b) Prioritized Experience Replay driven by the TD error.
# This agent switches each component on or off so their effects can be
# measured separately:
#
#   variant      heads   replay   identical to
#   ---------    -----   ------   ------------------------------
#   ddqn_per     1       PER      DDQN + PER
#   ddqn_2h      2       uniform  CR-DDQN without PER
#
# (dual=False, per=False) is DDQN and (dual=True, per=True) is CR-DDQN; those
# two keep using agents/ddqn_agent.py and agents/crddqn_agent.py so the v3
# checkpoints stay reproducible. Every other detail (network size, n-step
# returns, Huber loss, gradient clipping, epsilon schedule, PER settings,
# RISK_LOSS_WEIGHT) is copied from those two agents.

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from models.q_network import QNetwork
from models.dual_q_network import DualQNetwork
from agents.prioritized_replay_buffer import PrioritizedReplayBuffer
from config import *


class _UniformBuffer:
    """Uniform replay with the same 6-field layout as PrioritizedReplayBuffer."""

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, *transition):
        self.buffer.append(transition)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, r1, r2, next_states, dones = zip(*batch)
        return (states, actions, r1, r2, next_states, dones,
                None, np.ones(batch_size, dtype=np.float32))

    def update_priorities(self, idxs, td_errors):
        pass

    def __len__(self):
        return len(self.buffer)


class AblationAgent:

    def __init__(self, state_size, action_size, dual, per, risk_lambda=1.0):
        self.state_size, self.action_size = state_size, action_size
        self.dual, self.per = dual, per
        self.risk_lambda = risk_lambda
        self.device = torch.device("cpu")

        net_cls = DualQNetwork if dual else QNetwork
        self.q_network = net_cls(state_size, action_size).to(self.device)
        self.target_network = net_cls(state_size, action_size).to(self.device)
        self.update_target_network()
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=LEARNING_RATE)

        if per:
            self.memory = PrioritizedReplayBuffer(BUFFER_SIZE, alpha=PER_ALPHA,
                                                  beta_start=PER_BETA_START,
                                                  beta_frames=PER_BETA_FRAMES, eps=PER_EPS)
        else:
            self.memory = _UniformBuffer(BUFFER_SIZE)

        self.gamma = GAMMA
        self.epsilon, self.epsilon_min, self.epsilon_decay = EPSILON_START, EPSILON_MIN, EPSILON_DECAY
        self.n_step = N_STEP
        self.n_step_buffer = deque(maxlen=N_STEP)
        self.gamma_n = GAMMA ** N_STEP
        self.last_loss = self.last_loss_cost = self.last_loss_risk = None

    # ----- transitions: always two reward channels; single-head agents use their sum
    def remember(self, state, action, reward_cost, reward_risk, next_state, done):
        self.n_step_buffer.append((state, action, reward_cost, reward_risk, next_state, done))
        if len(self.n_step_buffer) < self.n_step and not done:
            return
        if done:
            while self.n_step_buffer:
                self._push_oldest()
                self.n_step_buffer.popleft()
        else:
            self._push_oldest()

    def _push_oldest(self):
        rc = rr = 0.0
        n_state, n_done = self.n_step_buffer[-1][4], self.n_step_buffer[-1][5]
        for i, (_s, _a, c, r, ns, dn) in enumerate(self.n_step_buffer):
            rc += (self.gamma ** i) * c
            rr += (self.gamma ** i) * r
            if dn:
                n_state, n_done = ns, dn
                break
        s0, a0 = self.n_step_buffer[0][0], self.n_step_buffer[0][1]
        self.memory.push(s0, a0, rc, rr, n_state, n_done)

    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())

    def _q(self, net, x):
        out = net(x)
        if self.dual:
            return out[0] + self.risk_lambda * out[1], out
        return out, out

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_size)
        with torch.no_grad():
            q, _ = self._q(self.q_network, torch.FloatTensor(state).unsqueeze(0))
        return int(torch.argmax(q).item())

    def train_step(self):
        if len(self.memory) < BATCH_SIZE:
            return
        s, a, rc, rr, ns, d, idxs, w = self.memory.sample(BATCH_SIZE)
        s = torch.FloatTensor(np.array(s))
        a = torch.LongTensor(a).unsqueeze(1)
        rc = torch.FloatTensor(rc).unsqueeze(1)
        rr = torch.FloatTensor(rr).unsqueeze(1)
        ns = torch.FloatTensor(np.array(ns))
        d = torch.FloatTensor(d).unsqueeze(1)
        w = torch.FloatTensor(w).unsqueeze(1)
        huber = nn.SmoothL1Loss(reduction="none")

        with torch.no_grad():                       # Double-DQN target, one shared next action
            q_next_online, _ = self._q(self.q_network, ns)
            next_a = q_next_online.argmax(dim=1, keepdim=True)
            tgt_out = self.target_network(ns)

        if self.dual:
            qc_all, qr_all = self.q_network(s)
            qc, qr = qc_all.gather(1, a), qr_all.gather(1, a)
            yc = rc + self.gamma_n * tgt_out[0].gather(1, next_a) * (1 - d)
            yr = rr + self.gamma_n * tgt_out[1].gather(1, next_a) * (1 - d)
            lc, lr = huber(qc, yc), huber(qr, yr)
            loss = (w * (lc + RISK_LOSS_WEIGHT * lr)).mean()
            td = ((qc - yc).detach().abs() + (qr - yr).detach().abs()).squeeze(1).numpy()
            self.last_loss_cost, self.last_loss_risk = lc.mean().item(), lr.mean().item()
        else:
            # scalar reward = cost channel + lambda * risk channel (lambda = 1 for the ablation)
            r = rc + self.risk_lambda * rr
            q = self.q_network(s).gather(1, a)
            y = r + self.gamma_n * tgt_out.gather(1, next_a) * (1 - d)
            l = huber(q, y)
            loss = (w * l).mean()
            td = (q - y).detach().abs().squeeze(1).numpy()
            self.last_loss = l.mean().item()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)
        self.optimizer.step()
        if self.per:
            self.memory.update_priorities(idxs, td)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
