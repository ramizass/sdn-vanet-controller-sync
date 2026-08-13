# models/dual_q_network.py
#
# Shared-backbone, two-head Q-network for Cost-Risk Decomposed Double DQN
# (CR-DDQN, agents/crddqn_agent.py) -- the proposed modification of this
# thesis, built on top of the same Double DQN update rule used by
# agents/ddqn_agent.py.
#
# A plain QNetwork (models/q_network.py) outputs one Q(s,a) trained on the
# scalarized reward -(alpha/tau + beta*n_fail)/5. This entangles the
# sync-overhead cost (dense, every step) with the migration-failure risk
# (sparse Poisson events) inside a single number. DualQNetwork instead keeps
# two value streams over the same shared features:
#
#   Q_cost(s,a) -- expected discounted sync-overhead-to-go (alpha/tau term)
#   Q_risk(s,a) -- expected discounted migration-failure-to-go (beta*n_fail term)
#
# The two heads are combined only at decision/bootstrap time
# (Q_total = Q_cost + RISK_LAMBDA * Q_risk, see agents/crddqn_agent.py),
# exposing a tunable risk-aversion knob (RISK_LAMBDA in config.py) instead
# of baking the cost/failure trade-off into fixed ALPHA/BETA reward weights.

import torch.nn as nn
import torch.nn.functional as F


class DualQNetwork(nn.Module):

    def __init__(self, state_size, action_size):

        super(DualQNetwork, self).__init__()

        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 128)

        self.cost_head = nn.Linear(128, action_size)
        self.risk_head = nn.Linear(128, action_size)

    def forward(self, x):

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        q_cost = self.cost_head(x)
        q_risk = self.risk_head(x)

        return q_cost, q_risk
