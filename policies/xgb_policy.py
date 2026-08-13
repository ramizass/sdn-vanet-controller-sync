"""
policies/xgb_policy.py -- XGBoost sync interval prediction policy.

Serves as the supervised ML baseline in the DDQN comparison study.
Uses a pre-trained XGBClassifier (train_xgb.py) that maps the same
10-feature normalised state vector used by DQN/DDQN to a predicted
optimal sync interval from ACTION_SPACE.

Key distinction from DQN/DDQN:
  - XGBoost is a static model: trained once offline on analytically-labelled data
  - No online learning or adaptation during evaluation
  - Cannot update its policy based on experienced rewards
  This motivates the use of RL for dynamic, non-stationary VANET environments.

XGBoost (gradient boosting) is selected over other supervised methods
because it represents the state-of-practice for tabular prediction tasks
and has demonstrated strong performance in vehicular network optimization
and SDN resource management contexts (Anuradha et al., 2024; Nature 2025).
"""

import os
import numpy as np
import joblib

from config import (ACTION_SPACE, TAU_PLACEMENT, MAX_STEPS, SPEED_MAX_TRAIN,
                    MIG_INTENSITY, MIG_EXPONENT, MU_MIG_MAX, MIGRATION_COUNT_MAX)

_MAX_INTERVAL = float(max(ACTION_SPACE))
_MODEL_PATH   = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'models', 'xgb_model.pkl'
)


class XGBPolicy:
    """
    Inference wrapper for the trained XGBoost classifier.

    Accepts the same 10 keyword arguments as DDQNPolicy.get_interval()
    so it can be dropped in to main.py's evaluation loop unchanged.
    """

    def __init__(self, model_path=None):
        """
        model_path : str, optional -- overrides the default
            models/xgb_model.pkl (the risk_lambda=1.0 headline baseline).
            Pass e.g. 'models/xgb_l2_model.pkl' to load a checkpoint
            trained with a different risk_lambda label weighting via
            `train_xgb.py --risk-lambda 2.0` (added 2026-08-01, for
            comparing XGBoost against a CR-DDQN checkpoint under the same
            risk weighting). Defaults to the original hardcoded path so
            every existing caller (main.py's headline run) is unaffected.
        """
        path = model_path if model_path is not None else _MODEL_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"XGBoost model not found at {path}. "
                "Run train_xgb.py first."
            )
        bundle = joblib.load(path)
        self.model = bundle['model']
        self.label_encoder = bundle['label_encoder']

    def _normalize(self, vehicle_count, migration_rate, staleness, avg_speed,
                   predicted_handover_rate, current_interval, migration_count,
                   time_since_migration, failure_rate, recent_cost):
        # Feature [5]: migration pressure mu_mig, identical to sdn_env._get_state()
        # and DQNPolicy/DDQNPolicy. Recalibrated 2026-07-08 (speed term
        # dropped, exponent 2->0.7) -- see config.py's MIG_INTENSITY comment.
        mu_mig_est = MIG_INTENSITY * (
            (vehicle_count / 100.0) ** MIG_EXPONENT
        )

        norm = np.array([
            vehicle_count         / 150.0,
            migration_rate        / float(TAU_PLACEMENT),
            staleness             / _MAX_INTERVAL,
            avg_speed             / float(SPEED_MAX_TRAIN),
            predicted_handover_rate,
            float(np.clip(mu_mig_est / MU_MIG_MAX, 0.0, 1.0)),   # [5] ← fixed
            float(np.clip(migration_count / float(MIGRATION_COUNT_MAX), 0.0, 1.0)),
            time_since_migration  / float(MAX_STEPS),
            failure_rate,
            float(np.clip(recent_cost / 10.0, 0.0, 1.0)),
        ], dtype=np.float32)

        return norm

    def get_interval(
        self,
        vehicle_count,
        migration_rate,
        staleness,
        avg_speed,
        predicted_handover_rate,
        current_interval,
        migration_count,
        time_since_migration,
        failure_rate,
        recent_cost
    ):
        """
        Predict the optimal sync interval given the current network state.

        Parameters match DDQNPolicy.get_interval() for drop-in compatibility.

        Returns
        -------
        int -- predicted sync interval in seconds (member of ACTION_SPACE)
        """
        state = self._normalize(
            vehicle_count, migration_rate, staleness, avg_speed,
            predicted_handover_rate, current_interval, migration_count,
            time_since_migration, failure_rate, recent_cost
        )
        encoded = self.model.predict(state.reshape(1, -1))[0]
        return int(self.label_encoder.inverse_transform([encoded])[0])