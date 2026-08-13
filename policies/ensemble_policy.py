# policies/ensemble_policy.py
#
# Q-value-averaged ensemble evaluation policy (2026-07-11).
#
# WHY: utils/multi_seed.py's checkpoint-selection protocol (DIVERSITY_MIN +
# REGRET_MAX_PCT, see that file) picks a SINGLE best seed per agent. Looking
# at results/multiseed_regret.csv's "verdict" column, several seeds besides
# the single selected best are ALSO individually "SEHAT" (worst-case regret
# <= REGRET_MAX_PCT) but lose the single-seed selection on a diversity or
# regret tie-break. Averaging Q-values across several independently-trained
# SEHAT seeds is a standard ensembling idea (variance reduction from
# averaging independently-initialised models trained on the same task) --
# it does NOT touch the reward/environment/protocol, and it is NOT
# guaranteed to help. It is evaluated here through the exact same SUMO
# scenarios and metrics as every other policy in main.py, on equal footing.
#
# Requires NO retraining: reuses already-trained per-seed checkpoints
# produced by utils/multi_seed.py (models/{tag}_seed{seed}.pth).

import numpy as np
import torch

from models.q_network import QNetwork
from models.dual_q_network import DualQNetwork

from config import *


class EnsemblePolicy:
    """
    Evaluation policy that loads several independently-trained seed
    checkpoints of the SAME agent type (DQN or CR-DDQN), averages their
    Q-value output for a given state, and takes the greedy action over the
    averaged Q-values.

    State features/normalisation are IDENTICAL to DQNPolicy/CRDDQNPolicy --
    must match exactly what every ensembled checkpoint was trained on.
    """

    def __init__(self, tag, seeds, is_dual=False, risk_lambda=None):
        """
        Parameters
        ----------
        tag         : str        -- "dqn" or "crddqn"; builds
                       models/{tag}_seed{s}.pth checkpoint paths
        seeds       : list[int]  -- which seed checkpoints to ensemble
        is_dual     : bool       -- True for CR-DDQN's DualQNetwork (two
                       Q-heads), False for DQN's plain QNetwork
        risk_lambda : float or None -- Q_total = Q_cost + risk_lambda*Q_risk
                       combination weight, only used when is_dual=True.
                       Defaults to config.RISK_LAMBDA.
        """
        self.is_dual = is_dual
        self.risk_lambda = risk_lambda if risk_lambda is not None else RISK_LAMBDA
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.nets = []
        for s in seeds:
            path = f"models/{tag}_seed{s}.pth"
            net = (
                DualQNetwork(STATE_SIZE, ACTION_SIZE)
                if is_dual
                else QNetwork(STATE_SIZE, ACTION_SIZE)
            )
            net.load_state_dict(torch.load(path, map_location=self.device))
            net.eval()
            self.nets.append(net)

        if not self.nets:
            raise ValueError(
                f"EnsemblePolicy got an empty seed list for tag={tag}"
            )

    def get_interval(
        self,
        vehicle_count,
        migration_rate,
        staleness,
        avg_speed,
        predicted_handover_rate,
        current_interval=None,
        migration_count=0,
        time_since_migration=0,
        failure_rate=0.0,
        recent_cost=0.0
    ):
        # Identical state construction to DQNPolicy/CRDDQNPolicy.
        MAX_INTERVAL = float(max(ACTION_SPACE))

        # Feature [5]: estimated migration pressure mu_mig, identical to
        # SDNVANETEnv._get_state() / DQNPolicy / CRDDQNPolicy / XGBPolicy.
        mu_mig_est = MIG_INTENSITY * ((vehicle_count / 100.0) ** MIG_EXPONENT)

        raw = np.array([
            vehicle_count,            # [0] vehicle density
            migration_rate,           # [1] recent migration rate
            staleness,                # [2] staleness = current sync interval
            avg_speed,                # [3] average vehicle speed
            predicted_handover_rate,  # [4] handover probability proxy
            mu_mig_est,               # [5] estimated migration pressure
            migration_count,          # [6] cumulative migration count
            time_since_migration,     # [7] steps since last migration
            failure_rate,             # [8] cumulative failure ratio
            recent_cost               # [9] cost from previous step
        ], dtype=np.float32)

        state = np.array([
            raw[0] / 150.0,
            raw[1] / float(TAU_PLACEMENT),
            raw[2] / MAX_INTERVAL,
            raw[3] / float(SPEED_MAX_TRAIN),
            raw[4],
            np.clip(raw[5] / MU_MIG_MAX, 0.0, 1.0),
            np.clip(raw[6] / float(MIGRATION_COUNT_MAX), 0.0, 1.0),
            raw[7] / float(MAX_STEPS),
            raw[8],
            np.clip(raw[9] / 10.0, 0.0, 1.0),
        ], dtype=np.float32)

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        q_sum = None
        with torch.no_grad():
            for net in self.nets:
                if self.is_dual:
                    q_cost, q_risk = net(state_tensor)
                    q = q_cost + self.risk_lambda * q_risk
                else:
                    q = net(state_tensor)
                q_sum = q if q_sum is None else q_sum + q

        q_avg = q_sum / len(self.nets)
        action = int(torch.argmax(q_avg).item())

        return ACTION_SPACE[action]
