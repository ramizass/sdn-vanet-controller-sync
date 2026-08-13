import numpy as np
import torch

from agents.dqn_agent import DQNAgent

from config import *


class DQNPolicy:
    """
    Evaluation policy wrapping a trained DQNAgent.

    State features passed to the network must match EXACTLY the
    features used during training in SDNVANETEnv._get_state():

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

    def __init__(self):

        self.agent = DQNAgent(
            STATE_SIZE,
            ACTION_SIZE
        )

        # load trained model
        self.agent.q_network.load_state_dict(

            torch.load(
                "models/dqn_model.pth",
                map_location=self.agent.device
            )
        )

        self.agent.q_network.eval()

        # CRITICAL: disable exploration for evaluation
        # epsilon=1.0 (EPSILON_START) causes fully random actions during eval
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
        # Build raw state then normalise to match SDNVANETEnv._normalize_state()
        MAX_INTERVAL = float(max(ACTION_SPACE))   # 15

        # Feature [5]: estimated migration pressure mu_mig, identical to
        # SDNVANETEnv._get_state() and DDQNPolicy/XGBPolicy. Recalibrated
        # 2026-07-08 (speed term dropped, exponent 2->0.7) -- see
        # config.py's MIG_INTENSITY comment.
        mu_mig_est = MIG_INTENSITY * (
            (vehicle_count / 100.0) ** MIG_EXPONENT
        )

        raw = np.array([
            vehicle_count,           # [0] vehicle density
            migration_rate,          # [1] recent migration rate
            staleness,                # [2] staleness = current sync interval
            avg_speed,                # [3] average vehicle speed
            predicted_handover_rate, # [4] handover probability proxy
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

        action = self.agent.select_action(
            state
        )

        interval = ACTION_SPACE[action]

        return interval