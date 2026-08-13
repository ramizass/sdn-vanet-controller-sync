import random
import numpy as np

from config import *

from metrics.cost import (
    compute_sync_cost,
    compute_migration_cost,
    compute_joint_cost
)


class SDNVANETEnv:
    """
    Abstract synthetic environment for offline RL training.

    State features (10-dim) are identical in definition and index to those
    computed in the SUMO-Mininet evaluation environment (main.py).

    Feature index mapping:
      [0] vehicle_density      - vehicle count (20-150)
      [1] migration_rate       - migration events in last TAU_PLACEMENT steps
      [2] staleness            - current sync interval (proxy for network staleness)
      [3] avg_speed            - mean vehicle speed (2-10 m/s, revised 2026-07-22
                                  to match realistic Manhattan grid speeds)
      [4] predicted_handover   - handover probability proxy (0-1)
      [5] migration_pressure   - estimated mu_mig from density and speed (normalised)
      [6] migration_count      - cumulative migration count (clipped to
                                  MIGRATION_COUNT_MAX, decoupled from episode
                                  length -- REVISED 2026-07-28, see
                                  config.py's MIGRATION_COUNT_MAX comment)
      [7] time_since_migration - steps elapsed since last migration
      [8] failure_rate         - cumulative migration failure ratio (0-1)
      [9] recent_cost          - total cost from previous step

    Feature [5] rationale
    ---------------------
    mu_mig = MIG_INTENSITY x (n/100)^MIG_EXPONENT encodes the expected
    boundary-crossing intensity derived from measurable traffic state
    (density n). Recalibrated 2026-07-23 against realised SUMO data on the
    6x6/1000x1000m grid -- see config.py's MIG_INTENSITY comment; the speed
    term was dropped because realised data showed no measurable speed
    effect. It is a NON-LINEAR (power-law) combination of [0]: the
    Q-network cannot reconstruct it from that feature alone without
    learning the specific MIG_EXPONENT-power transformation. Providing it
    directly gives the network access to the key quantity that determines
    tau*, accelerating convergence and improving policy quality.

    Previously, feature [5] was a duplicate of feature [2] (both equal to
    current_interval / MAX_INTERVAL), reducing the effective state dimension
    from 10 to 9.  This redundancy has been corrected.

    Migration model (mobility-driven, event-based)
    -----------------------------------------------
    Expected migration events per step:

        mu_mig = MIG_INTENSITY * (density/100)^0.7   (recalibrated 2026-07-08;
        speed term dropped, no measurable effect in realised SUMO data)

    Realised events ~ Poisson(mu_mig). Each event fails independently with:

        fail_prob(tau) = P0 + KAPPA * tau

    A LONGER sync interval (larger tau) yields staler controller state and
    higher fail_prob, but LOWER per-step synchronisation cost (ALPHA/tau).
    This trade-off is the core optimisation problem the RL agent solves.

    Optimal tau (continuous relaxation):
        tau* = sqrt(ALPHA / (BETA * mu_mig * KAPPA))
    """

    def __init__(self):
        self.current_step = 0
        self.state_size = STATE_SIZE
        self.action_size = ACTION_SIZE
        self.reset()

    # ------------------------------------------------------------------
    # RESET
    # ------------------------------------------------------------------

    def reset(self):
        self.current_step = 0

        self.vehicle_density = random.randint(20, 150)
        self.avg_speed = random.uniform(SPEED_MIN_TRAIN, SPEED_MAX_TRAIN)

        # Predicted handover probability proxy.
        # Computed from speed and density: higher values of both increase
        # the likelihood of AP boundary crossing.  Small Gaussian noise
        # models prediction uncertainty.  In evaluation, kinematic Dead
        # Reckoning from SUMO mobility traces is used instead.
        base_ho = (
            (self.avg_speed / float(SPEED_MAX_TRAIN)) * 0.6
            + (self.vehicle_density / 150.0) * 0.4
        )
        self.predicted_handover = max(
            0.0, min(1.0, base_ho + random.gauss(0, 0.05))
        )

        self.last_action = 0
        self.last_migration_step = 0
        self.current_interval = ACTION_SPACE[0]

        # cumulative migration trackers (mirror main.py: migration_events / migration_fail)
        self.migration_events = 0
        self.migration_fail = 0

        self.recent_failure_rate = 0.0
        self.recent_cost = 0.0

        # track migration event steps for computing migration_rate
        self.recent_migration_steps = []

        return self._get_state()

    # ------------------------------------------------------------------
    # STATE CONSTRUCTION
    # ------------------------------------------------------------------

    def _get_state(self):
        """Build and return the normalised 10-dim observation vector."""

        time_since_migration = self.current_step - self.last_migration_step

        # staleness = current sync interval
        # (higher interval -> network state can be up to tau steps old)
        staleness = self.current_interval

        # migration rate: count of migration events in last TAU_PLACEMENT steps
        cutoff = self.current_step - TAU_PLACEMENT
        migration_rate = sum(
            1 for s in self.recent_migration_steps if s >= cutoff
        )

        # cumulative failure ratio (matches main.py feature [8] semantics)
        if self.migration_events > 0:
            failure_rate = self.migration_fail / self.migration_events
        else:
            failure_rate = 0.0

        # Feature [5]: estimated migration pressure.
        # Non-linear (power-law) function of density that directly encodes
        # mu_mig — the quantity determining tau*. Recalibrated 2026-07-08:
        # speed term dropped (no measurable effect in realised SUMO data),
        # see config.py's MIG_INTENSITY comment.
        mu_mig_est = MIG_INTENSITY * (
            (self.vehicle_density / 100.0) ** MIG_EXPONENT
        )

        raw = np.array([
            self.vehicle_density,                   # [0] vehicle count (20-150)
            migration_rate,                         # [1] recent migration rate
            staleness,                              # [2] staleness = sync interval
            self.avg_speed,                         # [3] avg speed (5-30 m/s)
            self.predicted_handover,                # [4] handover probability (0-1)
            mu_mig_est,                             # [5] estimated migration pressure
            self.migration_events,                   # [6] cumulative migrations (clipped in _normalize_state via MIGRATION_COUNT_MAX)
            time_since_migration,                   # [7] steps since last migration
            failure_rate,                           # [8] cumulative failure ratio (0-1)
            self.recent_cost                        # [9] total cost from last step
        ], dtype=np.float32)

        return self._normalize_state(raw)

    def _normalize_state(self, raw):
        """
        Map each feature to roughly [0, 1] so all inputs to the Q-network
        are on a comparable scale.  Without normalisation, large-valued
        features (density 20-150, migration_count 0-100) dominate the
        network's first layer and mask the signal in unit-scale features
        (failure_rate, predicted_handover), causing the policy to ignore
        scenario context and collapse to a single action.

        Normalisation bounds match config constants so they remain
        consistent between the training env and the evaluation state
        vector constructed in main.py / dqn_policy.py / crddqn_policy.py.
        """
        MAX_INTERVAL = float(max(ACTION_SPACE))   # 15

        norm = np.array([
            raw[0] / 150.0,                           # vehicle_density    -> [0,1]
            raw[1] / float(TAU_PLACEMENT),            # migration_rate     -> [0,1]
            raw[2] / MAX_INTERVAL,                    # staleness          -> [0,1]
            raw[3] / float(SPEED_MAX_TRAIN),          # avg_speed          -> [0,1]
            raw[4],                                   # predicted_handover (already [0,1])
            np.clip(raw[5] / MU_MIG_MAX, 0.0, 1.0),  # migration_pressure -> [0,1]
            np.clip(raw[6] / float(MIGRATION_COUNT_MAX), 0.0, 1.0),  # migration_count -> [0,1]
            raw[7] / float(MAX_STEPS),                # time_since_mig     -> [0,1]
            raw[8],                                   # failure_rate       (already [0,1])
            np.clip(raw[9] / 10.0, 0.0, 1.0),        # recent_cost        -> [0,1]
        ], dtype=np.float32)

        return norm

    # ------------------------------------------------------------------
    # STEP
    # ------------------------------------------------------------------

    def step(self, action):

        # =====================================
        # ACTION -> SYNC INTERVAL
        # =====================================
        # TAU_PLACEMENT batching is applied in the *evaluation* environment
        # (main.py) where the policy is queried only every TAU_PLACEMENT steps
        # for realism.  In *training* the agent selects an action every step
        # so every transition stored in the replay buffer uses the action that
        # actually produced the reward (accurate credit assignment).

        sync_interval = ACTION_SPACE[action]

        previous_interval = self.current_interval
        self.current_interval = sync_interval
        interval_changed = (sync_interval != previous_interval)

        # =====================================
        # SYNCHRONIZATION COST (logging only)
        # =====================================
        # Detailed delay model for per-scenario metric breakdown.
        # The reward uses compute_joint_cost (ALPHA/tau), not this value.

        if self.current_step % sync_interval == 0:
            sync_cost, sync_delay = compute_sync_cost(self.vehicle_density)
        else:
            sync_cost = 0.0
            sync_delay = 0.0

        # =====================================
        # EVENT-DRIVEN MIGRATION
        # =====================================
        # mu_mig scales with density^0.7 (speed term dropped) — recalibrated
        # 2026-07-08 against REALISED mig_events counts from SUMO evaluation
        # runs (routes_{50,100,150}.rou.xml), not just planned route-file
        # crossings. See config.py's MIG_INTENSITY comment. Each realised
        # event independently fails with fail_prob = P0 + KAPPA * tau
        # (linear staleness model).

        staleness = sync_interval

        mu_mig = MIG_INTENSITY * (
            (self.vehicle_density / 100.0) ** MIG_EXPONENT
        )

        num_migrations = np.random.poisson(mu_mig)

        migration_cost = 0.0
        failures_this_step = 0

        for _ in range(num_migrations):
            event_cost, success = compute_migration_cost(
                avg_speed=self.avg_speed,
                staleness=staleness
            )
            migration_cost += event_cost

            self.migration_events += 1
            self.recent_migration_steps.append(self.current_step)
            self.last_migration_step = self.current_step

            if not success:
                self.migration_fail += 1
                failures_this_step += 1

        # prune old migration steps outside lookback window
        cutoff = self.current_step - 2 * TAU_PLACEMENT
        self.recent_migration_steps = [
            s for s in self.recent_migration_steps if s >= cutoff
        ]

        # =====================================
        # JOINT COST  (thesis metric)
        # C_total(t) = alpha/tau(t) + beta * n_fail(t)
        # =====================================

        joint_cost = compute_joint_cost(
            tau=sync_interval,
            n_fail=failures_this_step
        )

        if self.migration_events > 0:
            self.recent_failure_rate = self.migration_fail / self.migration_events
        else:
            self.recent_failure_rate = 0.0

        self.recent_cost = joint_cost

        # =====================================
        # REWARD  (realised stochastic cost)
        # =====================================
        # The reward is the REALISED per-step joint cost, INCLUDING the
        # stochastic migration-failure penalty (beta * n_fail). This is kept
        # deliberately stochastic: the agent must learn a good synchronisation
        # policy from noisy experience WITHOUT being handed the analytic
        # expected-cost model. That is precisely what justifies a learning (RL)
        # approach over a closed-form tau* lookup, and it mirrors a real SDN
        # controller that does not know mu_mig / fail_prob(tau) in advance.
        #
        # The high variance of the failure spikes -- which can make DDQN's
        # double estimator variance-averse and collapse it onto the short,
        # low-failure interval tau=2 -- is mitigated on the LEARNING side
        # (larger minibatch averages the spikes out per gradient update; see
        # BATCH_SIZE in config.py), NOT by altering the reward or its optimum.
        # Dividing by 5.0 keeps per-step rewards roughly in [-1, 0] for stable
        # gradient norms.
        reward = -joint_cost / 5.0

        # =====================================
        # UPDATE ENVIRONMENT
        # =====================================

        self._update_environment()

        next_state = self._get_state()

        self.current_step += 1

        done = self.current_step >= MAX_STEPS

        info = {
            "sync_interval":    sync_interval,
            "sync_cost":        sync_cost,
            "migration_cost":   migration_cost,
            "joint_cost":       joint_cost,
            "num_migrations":   num_migrations,
            "failures_this_step": failures_this_step,
            "interval_changed": interval_changed
        }

        return next_state, reward, done, info

    # ------------------------------------------------------------------
    # ENVIRONMENT DYNAMICS
    # ------------------------------------------------------------------

    def _update_environment(self):
        """
        Advance traffic state by one step.

        Density and speed follow bounded random walks to model vehicle
        arrivals/departures and acceleration/deceleration.  Handover
        probability is recomputed from the updated state.
        """

        # Density: bounded random walk in [20, 150]
        traffic_change = random.randint(-10, 10)
        self.vehicle_density = max(
            20, min(150, self.vehicle_density + traffic_change)
        )

        # Speed: bounded random walk in [SPEED_MIN_TRAIN, SPEED_MAX_TRAIN]
        speed_change = random.uniform(-2, 2)
        self.avg_speed = max(
            SPEED_MIN_TRAIN, min(SPEED_MAX_TRAIN, self.avg_speed + speed_change)
        )

        # Handover probability: recomputed from updated state with noise
        base_ho = (
            (self.avg_speed / float(SPEED_MAX_TRAIN)) * 0.6
            + (self.vehicle_density / 150.0) * 0.4
        )
        self.predicted_handover = max(
            0.0, min(1.0, base_ho + random.gauss(0, 0.05))
        )