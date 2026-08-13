# agents/crddqn_agent.py
#
# Cost-Risk Decomposed Double DQN (CR-DDQN) -- proposed algorithmic
# modification of this thesis, built on the same Double DQN backbone as
# agents/ddqn_agent.py (Van Hasselt et al., 2016), combined with Prioritized
# Experience Replay (Schaul et al., 2016).
#
# WHY: vanilla DQN/DDQN learn one Q(s,a) for the scalarized reward
# -(alpha/tau + beta*n_fail)/5. Sync-overhead cost is dense (paid every
# step); migration-failure risk is sparse (Poisson events, mu_mig ~
# 0.02-0.16/step). The scalar is dominated by the overhead term almost
# everywhere (see config.py's tau* derivation -- tau=15 is cost-optimal in
# most density/speed regimes), so a well-trained scalarized agent has
# little incentive to trade cost for a lower failure rate, even though
# this thesis tracks failure rate as an INDEPENDENT metric, not merely a
# term folded into one cost number.
#
# CR-DDQN keeps the Double DQN action-selection/target rule unchanged, but
# learns two Q-heads (models/dual_q_network.py) on the two reward
# components separately:
#   Q_cost(s,a) <- reward_cost_t = -(ALPHA/tau_t)/5
#   Q_risk(s,a) <- reward_risk_t = -(BETA*n_fail_t)/5
# combined only at decision/bootstrap time:
#   Q_total(s,a) = Q_cost(s,a) + RISK_LAMBDA * Q_risk(s,a)
#
# RISK_LAMBDA=1.0 exactly recovers vanilla DDQN's objective (apples-to-apples
# baseline through two heads instead of one); RISK_LAMBDA far from 1 gives a
# tunable cost-vs-reliability operating point for a Pareto-style sensitivity
# study, without re-deriving ALPHA/BETA or touching the environment/reward.
#
# PER addresses a problem already documented in config.py's BATCH_SIZE
# comment: rare failure transitions are drowned out by uniform sampling.
# Priorities are driven by the COMBINED |TD_cost| + |TD_risk| error, so a
# transition where either head is still wrong gets resampled more often.

import random
from collections import deque
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

from models.dual_q_network import DualQNetwork
from agents.prioritized_replay_buffer import PrioritizedReplayBuffer

from config import *


class CRDDQNAgent:

    def __init__(self, state_size, action_size, risk_lambda=None):

        self.state_size = state_size
        self.action_size = action_size

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Risk-aversion weight: Q_total = Q_cost + risk_lambda * Q_risk.
        # Defaults to config.RISK_LAMBDA (1.0 = apples-to-apples with DDQN)
        # but can be overridden per-instance for the lambda sensitivity sweep.
        self.risk_lambda = risk_lambda if risk_lambda is not None else RISK_LAMBDA

        # =========================
        # NETWORKS
        # =========================

        self.q_network = DualQNetwork(state_size, action_size).to(self.device)
        self.target_network = DualQNetwork(state_size, action_size).to(self.device)
        self.update_target_network()

        # =========================
        # OPTIMIZER
        # =========================

        self.optimizer = optim.Adam(
            self.q_network.parameters(),
            lr=LEARNING_RATE
        )

        # =========================
        # PRIORITIZED REPLAY BUFFER
        # =========================

        self.memory = PrioritizedReplayBuffer(
            BUFFER_SIZE,
            alpha=PER_ALPHA,
            beta_start=PER_BETA_START,
            beta_frames=PER_BETA_FRAMES,
            eps=PER_EPS
        )

        # =========================
        # RL PARAMETERS (identical to DQN/DDQN for a fair comparison)
        # =========================

        self.gamma = GAMMA
        self.epsilon = EPSILON_START
        self.epsilon_min = EPSILON_MIN
        self.epsilon_decay = EPSILON_DECAY

        # N-step returns, identical scheme to DQN/DDQN, applied to each
        # reward channel separately so both heads bootstrap consistently.
        self.n_step = N_STEP
        self.n_step_buffer = deque(maxlen=N_STEP)
        self.gamma_n = GAMMA ** N_STEP

        # last_loss_cost / last_loss_risk are set inside train_step() below
        # (already used by train_crddqn.py for diagnostic logging). Explicit
        # None init added (2026-07-09) so utils/multi_seed.py's convergence
        # logging can safely getattr() these before the first real
        # train_step() call (i.e. before len(memory) >= BATCH_SIZE) without
        # an AttributeError.
        self.last_loss_cost = None
        self.last_loss_risk = None

    def remember(self, state, action, reward_cost, reward_risk, next_state, done):
        """Push a transition, converting the stream into n-step transitions
        for BOTH reward channels simultaneously."""
        self.n_step_buffer.append(
            (state, action, reward_cost, reward_risk, next_state, done)
        )

        if len(self.n_step_buffer) < self.n_step and not done:
            return

        if done:
            while len(self.n_step_buffer) > 0:
                Rc, Rr, n_state, n_done = self._n_step_return()
                s0, a0 = self.n_step_buffer[0][0], self.n_step_buffer[0][1]
                self.memory.push(s0, a0, Rc, Rr, n_state, n_done)
                self.n_step_buffer.popleft()
        else:
            Rc, Rr, n_state, n_done = self._n_step_return()
            s0, a0 = self.n_step_buffer[0][0], self.n_step_buffer[0][1]
            self.memory.push(s0, a0, Rc, Rr, n_state, n_done)

    def _n_step_return(self):
        """Discounted reward sum over the current window, for both reward
        channels, stopping at any done."""
        Rc, Rr = 0.0, 0.0
        n_state, n_done = self.n_step_buffer[-1][4], self.n_step_buffer[-1][5]
        for i, (_s, _a, rc, rr, ns, dn) in enumerate(self.n_step_buffer):
            Rc += (self.gamma ** i) * rc
            Rr += (self.gamma ** i) * rr
            if dn:
                n_state, n_done = ns, dn
                break
        return Rc, Rr, n_state, n_done

    def update_target_network(self):
        self.target_network.load_state_dict(
            self.q_network.state_dict()
        )

    def select_action(self, state):
        # epsilon-greedy over the COMBINED policy
        if random.random() < self.epsilon:
            return random.randrange(self.action_size)

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_cost, q_risk = self.q_network(state_tensor)
            q_total = q_cost + self.risk_lambda * q_risk

        return torch.argmax(q_total).item()

    def train_step(self):

        if len(self.memory) < BATCH_SIZE:
            return

        (states, actions, rewards_cost, rewards_risk, next_states, dones,
         idxs, is_weights) = self.memory.sample(BATCH_SIZE)

        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards_cost = torch.FloatTensor(rewards_cost).unsqueeze(1).to(self.device)
        rewards_risk = torch.FloatTensor(rewards_risk).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        is_weights_t = torch.FloatTensor(is_weights).unsqueeze(1).to(self.device)

        # =========================
        # CURRENT Q (both heads)
        # =========================

        q_cost_all, q_risk_all = self.q_network(states)
        current_q_cost = q_cost_all.gather(1, actions)
        current_q_risk = q_risk_all.gather(1, actions)

        # =========================
        # DOUBLE-DQN TARGET (both heads share ONE next-action, chosen from
        # the combined policy, so the two heads stay consistent with what
        # the agent actually does -- not each head picking its own
        # hypothetical "best" next action).
        # =========================

        with torch.no_grad():
            next_q_cost_online, next_q_risk_online = self.q_network(next_states)
            next_q_total_online = next_q_cost_online + self.risk_lambda * next_q_risk_online
            next_actions = next_q_total_online.argmax(dim=1, keepdim=True)

            next_q_cost_target, next_q_risk_target = self.target_network(next_states)
            next_q_cost = next_q_cost_target.gather(1, next_actions)
            next_q_risk = next_q_risk_target.gather(1, next_actions)

            target_q_cost = rewards_cost + self.gamma_n * next_q_cost * (1 - dones)
            target_q_risk = rewards_risk + self.gamma_n * next_q_risk * (1 - dones)

        td_error_cost = current_q_cost - target_q_cost
        td_error_risk = current_q_risk - target_q_risk

        # =========================
        # LOSS (Huber, IS-weighted per PER)
        # =========================
        # RISK_LOSS_WEIGHT rebalances the risk head's contribution to the
        # SHARED backbone gradient (see config.py) -- reward_risk is zero
        # almost always but spikes ~10-75x larger than reward_cost on a
        # failure step, so an unweighted sum would let the risk head's rare,
        # large TD-error dominate fc1/fc2's updates. This is independent of
        # RISK_LAMBDA, which only affects the decision-time Q combination.

        huber = nn.SmoothL1Loss(reduction='none')
        loss_cost = huber(current_q_cost, target_q_cost)
        loss_risk = huber(current_q_risk, target_q_risk)

        loss = (is_weights_t * (loss_cost + RISK_LOSS_WEIGHT * loss_risk)).mean()

        # Exposed for diagnostic logging (train_crddqn.py) so an imbalance
        # between the two heads' loss magnitudes -- the exact failure mode
        # RISK_LOSS_WEIGHT is meant to prevent -- can be seen directly in
        # the training log instead of only inferred from the reward curve.
        self.last_loss_cost = loss_cost.mean().item()
        self.last_loss_risk = loss_risk.mean().item()

        # =========================
        # BACKPROP
        # =========================

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.q_network.parameters(),
            max_norm=10.0
        )

        self.optimizer.step()

        # =========================
        # UPDATE PER PRIORITIES
        # Combined |TD_cost| + |TD_risk| so a transition where either head
        # is still wrong gets resampled more often.
        # =========================

        combined_td = (
            td_error_cost.detach().abs() + td_error_risk.detach().abs()
        ).squeeze(1).cpu().numpy()

        self.memory.update_priorities(idxs, combined_td)

        # =========================
        # EPSILON DECAY
        # =========================

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay