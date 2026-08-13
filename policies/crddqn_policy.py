import numpy as np
import torch

from agents.crddqn_agent import CRDDQNAgent

from config import *


class CRDDQNPolicy:
    """
    Evaluation policy wrapping a trained CRDDQNAgent (Cost-Risk Decomposed
    Double DQN, this thesis's proposed modification).

    State features passed to the network must match EXACTLY the features
    used during training in SDNVANETEnv._get_state() -- identical to
    DDQNPolicy/DQNPolicy for a fair, apples-to-apples comparison:

      [0] vehicle_count       - number of active vehicles
      [1] migration_rate      - migrations in last TAU_PLACEMENT steps
      [2] staleness           - current sync interval (staleness proxy)
      [3] avg_speed           - mean vehicle speed
      [4] predicted_handover  - predicted handover rate
      [5] migration_pressure  - estimated mu_mig from density and speed
      [6] migration_count     - cumulative migration count
      [7] time_since_migration - steps since last migration
      [8] failure_rate        - recent migration failure rate
      [9] recent_cost         - total cost from previous step
    """

    def __init__(self, risk_lambda=None, model_path="models/crddqn_model.pth"):
        """
        Parameters
        ----------
        risk_lambda : float or None -- combination weight for Q_total =
            Q_cost + risk_lambda*Q_risk at decision time. Defaults to
            config.RISK_LAMBDA. Used both by CRDDQNAgent's action selection
            AND must match whatever risk_lambda the loaded checkpoint was
            TRAINED/selected with (see utils/multi_seed.py's --risk-lambdas
            sweep) for the model's behaviour to be meaningful -- pass the
            same value used to pick this checkpoint's best seed.
        model_path : str -- checkpoint to load. Defaults to the single
            apples-to-apples (lambda=1) model; main_lambda_sweep.py passes
            "models/crddqn_l<lambda>_model.pth" for each swept value.
        """

        self.agent = CRDDQNAgent(
            STATE_SIZE,
            ACTION_SIZE,
            risk_lambda=risk_lambda
        )

        self.agent.q_network.load_state_dict(
            torch.load(
                model_path,
                map_location=self.agent.device
            )
        )

        self.agent.q_network.eval()

        # CRITICAL: disable exploration for evaluation
        self.agent.epsilon = 0.0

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
        MAX_INTERVAL = float(max(ACTION_SPACE))   # 15

        # Feature [5]: estimated migration pressure mu_mig, identical to
        # SDNVANETEnv._get_state() / DDQNPolicy / DQNPolicy / XGBPolicy.
        # Recalibrated 2026-07-08 (speed term dropped, exponent 2->0.7) --
        # see config.py's MIG_INTENSITY comment.
        mu_mig_est = MIG_INTENSITY * (
            (vehicle_count / 100.0) ** MIG_EXPONENT
        )

        raw = np.array([
            vehicle_count,           # [0] vehicle density
            migration_rate,          # [1] recent migration rate
            staleness,               # [2] staleness = current sync interval
            avg_speed,               # [3] average vehicle speed
            predicted_handover_rate, # [4] handover probability proxy
            mu_mig_est,              # [5] estimated migration pressure
            migration_count,         # [6] cumulative migration count
            time_since_migration,    # [7] steps since last migration
            failure_rate,            # [8] cumulative failure ratio
            recent_cost              # [9] cost from previous step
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

        action = self.agent.select_action(state)

        interval = ACTION_SPACE[action]

        return interval
