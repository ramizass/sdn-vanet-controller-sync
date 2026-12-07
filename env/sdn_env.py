import random
import numpy as np
from collections import deque
from config import *


class SDNVANETEnv:
    """[v3 2026-11-11] Synthetic training environment, staleness-aware and
    event-based (see the v3 block at the bottom of config.py).

    Step t (identical ordering to main_v3.py):
      1. the agent observes s_t and picks tau_t; a synchronisation is
         executed at the end of step t iff age_t = t - t_last >= tau_t
         (cost ALPHA);
      2. traffic advances to t+1 (regime-switching density/speed);
      3. m_{t+1} ~ Poisson(mu_mig(n, v)) migrations occur, each failing
         with probability min(1, P0 + KAPPA * age_{t+1});
      4. the predictor output for steps t+2..t+1+H is drawn from the
         calibrated recall / false-positive model.
    Separate RNG streams (traffic, migrations, failures, predictor) make
    the traffic, migration and failure realisations independent of the
    actions taken (common random numbers across policies).

    Feature index mapping (normalisation in _normalize_state):
      [0] vehicle count  [1] migrations in last TAU_PLACEMENT steps
      [2] age of the replicated state (steps since last synchronisation)
      [3] mean speed  [4] predicted migrations within PRED_HORIZON steps
      [5] mu_mig(n, v)  [6] cumulative migrations  [7] steps since last
      migration  [8] cumulative failure ratio  [9] cost of previous step
    """

    def __init__(self, seed=None):
        self.state_size = STATE_SIZE
        self.action_size = ACTION_SIZE
        self.seed(random.randrange(2 ** 31) if seed is None else seed)
        self.reset()

    def seed(self, s):
        self.rng_traffic = np.random.default_rng(s)
        self.rng_mig = np.random.default_rng(s + 1)
        self.rng_fail = np.random.default_rng(s + 2)
        self.rng_pred = np.random.default_rng(s + 3)

    # ---------------- traffic process ----------------
    def _new_target(self):
        self.n_tgt = self.rng_traffic.uniform(20, 150)
        self.v_tgt = self.rng_traffic.uniform(SPEED_MIN_TRAIN, SPEED_MAX_TRAIN)

    def _update_traffic(self):
        if self.rng_traffic.random() < REGIME_SWITCH_P:
            self._new_target()
        self.n += REGIME_RELAX * (self.n_tgt - self.n) + self.rng_traffic.normal(0, DENSITY_NOISE_SD)
        self.v += REGIME_RELAX * (self.v_tgt - self.v) + self.rng_traffic.normal(0, SPEED_NOISE_SD)
        self.n = float(np.clip(self.n, 20, 150))
        self.v = float(np.clip(self.v, SPEED_MIN_TRAIN, SPEED_MAX_TRAIN))

    def _mu(self):
        return mu_mig_model(self.n, self.v)

    def _draw_pred(self):
        true_window = int(sum(self.future))
        tp = self.rng_pred.binomial(true_window, PRED_RECALL) if true_window else 0
        fp = self.rng_pred.poisson(max(PRED_FP0 + PRED_FP1 * self.n / 100.0, 0.0))
        return int(tp + fp)

    # ---------------- gym-like API ----------------
    def reset(self):
        self.current_step = 0
        self._new_target()
        self.n, self.v = self.n_tgt, self.v_tgt
        self._new_target()
        self.last_sync = 0
        self.migration_events = 0
        self.migration_fail = 0
        self.last_migration_step = 0
        self.recent_migration_steps = []
        self.recent_cost = 0.0
        self.future = deque(self.rng_mig.poisson(self._mu(), size=PRED_HORIZON).tolist())
        self.pred = self._draw_pred()
        # legacy attribute names used by utils/policy_audit.py
        self.vehicle_density, self.avg_speed = self.n, self.v
        return self._get_state()

    def _raw_state(self):
        t = self.current_step
        mig_rate = sum(1 for s in self.recent_migration_steps if s >= t - TAU_PLACEMENT)
        fr = self.migration_fail / self.migration_events if self.migration_events else 0.0
        return np.array([self.n, mig_rate, t - self.last_sync, self.v, self.pred,
                         self._mu(), self.migration_events, t - self.last_migration_step,
                         fr, self.recent_cost], dtype=np.float32)

    def _get_state(self):
        return self._normalize_state(self._raw_state())

    @staticmethod
    def _normalize_state(raw):
        return np.array([
            raw[0] / 150.0,
            raw[1] / float(TAU_PLACEMENT),
            min(raw[2], AGE_NORM) / AGE_NORM,
            raw[3] / float(SPEED_MAX_TRAIN),
            min(raw[4], PRED_NORM) / PRED_NORM,
            np.clip(raw[5] / MU_MIG_MAX, 0.0, 1.0),
            np.clip(raw[6] / float(MIGRATION_COUNT_MAX), 0.0, 1.0),
            min(raw[7], MAX_STEPS) / float(MAX_STEPS),
            raw[8],
            np.clip(raw[9] / 10.0, 0.0, 1.0),
        ], dtype=np.float32)

    def step(self, action, tau=None):
        tau = ACTION_SPACE[action] if tau is None else tau
        t = self.current_step
        synced = (t - self.last_sync) >= tau
        if synced:
            self.last_sync = t
        # advance to t+1
        self.current_step = t + 1
        self._update_traffic()
        self.vehicle_density, self.avg_speed = self.n, self.v
        m = int(self.future.popleft())
        self.future.append(int(self.rng_mig.poisson(self._mu())))
        age = self.current_step - self.last_sync
        pf = p_fail(age)   # [exp] config.p_fail (FAIL_MODEL-aware; linear = v3 model)
        fails = int(np.sum(self.rng_fail.random(m) < pf)) if m else 0
        if m:
            self.migration_events += m
            self.migration_fail += fails
            self.last_migration_step = self.current_step
            self.recent_migration_steps.extend([self.current_step] * m)
        self.recent_migration_steps = [s for s in self.recent_migration_steps
                                       if s >= self.current_step - 2 * TAU_PLACEMENT]
        sync_cost = ALPHA if synced else 0.0
        fail_cost = BETA * fails
        joint = sync_cost + fail_cost
        self.recent_cost = joint
        self.pred = self._draw_pred()
        done = self.current_step >= MAX_STEPS
        info = {"sync_interval": tau, "synced": synced, "sync_cost": sync_cost,
                "fail_cost": fail_cost, "joint_cost": joint, "num_migrations": m,
                "failures_this_step": fails, "age": age}
        return self._get_state(), -joint / 5.0, done, info
