import time
import random
import traci
import pandas as pd

from mininet.log import setLogLevel, info

from simulation.network_builder import create_network

from simulation.traci_manager import (
    predict_future_position,
    start_sumo,
    update_positions,
    set_vehicle_speeds,
    reset_speed_assignment,
    maintain_vehicle_density,
    reset_density_maintenance,
    mean_speed,
    seed_mobility,
    reset_station_mapping
)

from simulation.synchronization import (
    sync_controllers,
    proactive_state_transfer,
    GLOBAL_STATE
)

from metrics.cost import (
    compute_migration_cost,
    compute_joint_cost
)

from policies.static_policy import StaticPolicy
from policies.dqn_policy import DQNPolicy
from policies.crddqn_policy import CRDDQNPolicy
from policies.xgb_policy import XGBPolicy

from utils.logger import SimulationLogger
from utils.visualization import plot_results

from config import *


def run_simulation(net, stations, policy, label, min_speed, max_speed, target_density):
    last_interval = 3

    prev_ap = {}
    prev_ctrl = {}

    # migration cooldown memory
    last_migration = {}

    step = 0

    migration_events = 0
    migration_fail = 0
    prev_mig_fail = 0       # tracks previous step's cumulative failures

    recent_migrations = []

    logger = SimulationLogger(f"{label}.csv")

    action_counter = {a: 0 for a in ACTION_SPACE}

    # ===================================================
    # STATE TRACKING for RL policy state construction
    # These mirror SDNVANETEnv state variables so the
    # policy receives features matching its training.
    # ===================================================

    last_migration_step = 0    # step when last migration occurred
    prev_total_cost = 0.0      # total cost from the previous step

    # predicted_handover_rate persists across steps (one-step lag).
    # Initialized before loop so the first policy call gets a valid value (0.0).
    # Matches training env where predicted_handover is carried from previous step.
    predicted_handover_rate = 0.0

    while step < SIMULATION_STEPS:

        traci.simulationStep()
        predicted_handover_count = 0
        # NOTE: do NOT reset predicted_handover_rate here.
        # It is updated at the END of each step so the NEXT step's policy
        # call sees the rate computed from the current step's vehicle loop.

        # =========================
        # DENSITY MAINTENANCE & POSITION UPDATE
        # =========================

        # Closed-loop density maintenance (2026-07-24): top up active
        # vehicle count toward target_density BEFORE reading positions, so
        # freshly spawned vehicles are reflected in this step's veh_ids /
        # state features. See traci_manager.py's module docstring for why
        # this replaced the old fixed-batch route file approach.
        maintain_vehicle_density(target_density)

        veh_ids, vehicle_map = update_positions(stations)

        # cleanup old vehicles no longer active in the simulation
        active_set = set(veh_ids)

        prev_ctrl = {vid: ctrl for vid, ctrl in prev_ctrl.items() if vid in active_set}
        prev_ap = {vid: ap for vid, ap in prev_ap.items() if vid in active_set}

        set_vehicle_speeds(veh_ids, min_speed, max_speed)

        # [v2 2026-11-11] measured mean speed of the active vehicles (the
        # thesis version used the midpoint of the configured speed range,
        # which is not what the vehicles actually drive in SUMO).
        avg_speed = mean_speed(veh_ids)

        # =========================
        # STALENESS CALCULATION (DIAGNOSTIC ONLY)
        # =========================

        sync_cost_step = 0
        migration_cost_step = 0

        data_size = len(prev_ctrl)

        tx_delay = (data_size * NETWORK_STATE_BYTES) / BANDWIDTH
        prop_delay = DISTANCE / PROP_SPEED
        proc_delay = data_size * T_UPDATE

        sync_delay = (tx_delay + prop_delay + proc_delay)

        # staleness_log: time-based staleness for logging and diagnostics only.
        # Not passed to RL model or cost function — can grow unrealistically large
        # (e.g. fail_prob=1.0 after ~50 steps without sync if GLOBAL_STATE not reset).
        staleness_log = ((step - GLOBAL_STATE['last_sync_step']) + sync_delay)
        staleness_log *= STALENESS_DECAY

        # staleness_model: sync interval value used as staleness for BOTH:
        #   (a) RL state feature [2]  — matches training: staleness=current_interval
        #   (b) compute_migration_cost — keeps fail_prob in training range (max 0.35)
        staleness_model = last_interval

        # migration history (last 10 steps)
        recent_migrations = [s for s in recent_migrations if step - s <= 10]

        migration_rate = len(recent_migrations)

        # time since last migration (mirrors SDNVANETEnv feature [7])
        time_since_migration = step - last_migration_step

        # cumulative failure rate (mirrors SDNVANETEnv feature [8])
        if migration_events > 0:
            failure_rate = migration_fail / migration_events
        else:
            failure_rate = 0.0

        # =========================
        # POLICY
        # =========================

        if isinstance(policy, StaticPolicy):

            sync_interval = policy.get_interval()

            # keep last_interval coherent with the active interval so the
            # variable means the same thing for every policy type. (Static
            # never enters the RL/adaptive branch below, where last_interval
            # is otherwise updated.)
            last_interval = sync_interval

        else:

            # tau-based placement decision
            # [v2 2026-11-11] decision epoch aligned with training: the agents
            # are trained with one decision per step (env/sdn_env.py), so they
            # are also queried every DECISION_PERIOD (=1) step here. The thesis
            # version queried them every TAU_PLACEMENT (=10) steps.
            if step % DECISION_PERIOD == 0:

                if isinstance(policy, (DQNPolicy, XGBPolicy, CRDDQNPolicy)):

                    # Pass all 10 state features — shared interface for
                    # DQN, CR-DDQN, and XGBoost baseline (same normalisation).
                    last_interval = policy.get_interval(
                        vehicle_count=len(veh_ids),
                        migration_rate=migration_rate,
                        staleness=staleness_model,
                        avg_speed=avg_speed,
                        predicted_handover_rate=predicted_handover_rate,
                        current_interval=last_interval,
                        # REVISED 2026-07-28: pass the raw, uncapped cumulative
                        # count. Clipping to MAX_STEPS here previously coupled
                        # this feature's ceiling to episode length; each
                        # policy's own normalization now clips to
                        # MIGRATION_COUNT_MAX instead (see config.py's
                        # MIGRATION_COUNT_MAX comment for why).
                        migration_count=migration_events,
                        time_since_migration=time_since_migration,
                        failure_rate=failure_rate,
                        recent_cost=prev_total_cost
                    )

                else:

                    last_interval = policy.get_interval(
                        avg_speed,
                        migration_rate,
                        staleness_model,
                        len(veh_ids),
                        predicted_handover_rate
                    )

            sync_interval = last_interval

        # DQN/CR-DDQN action logging
        if label.startswith("dqn") or label.startswith("crddqn"):
            action_counter[sync_interval] += 1

        # =========================
        # SYNCHRONIZATION
        # =========================

        if step % sync_interval == 0:
            sync_cost_step, _ = sync_controllers(step, prev_ctrl)

        # =========================
        # VEHICLE LOOP: MIGRATION DETECTION
        # =========================

        for vid in veh_ids:

            if vid not in vehicle_map:
                continue

            sta = vehicle_map[vid]

            if sta.wintfs:

                intf = sta.wintfs[0]
                current_ap = intf.associatedTo

                if current_ap:

                    ap_name = current_ap.node.name
                    current_ctrl = AP_TO_CONTROLLER[ap_name]

                    # first appearance
                    if vid not in prev_ap:
                        prev_ap[vid] = ap_name
                        prev_ctrl[vid] = current_ctrl

                    else:
                        # ### PREDICTIVE HANDOVER & PROACTIVE TRANSFER ###
                        # Predict this vehicle's controller a few steps ahead;
                        # if it's about to cross domains, pre-stage its state
                        # at the target controller BEFORE the real handover
                        # happens (independent of the periodic tau-based sync
                        # above -- see Modul 16, Diagram B1).
                        future_x, future_y = predict_future_position(vid)
                        predicted_ctrl = 'c1' if future_x < 500 else 'c2'

                        if predicted_ctrl != current_ctrl:
                            predicted_handover_count += 1

                            # avoid repeated transfer spam
                            already_prepared = False

                            if 'prepared_handover' in GLOBAL_STATE:
                                if vid in GLOBAL_STATE['prepared_handover']:
                                    already_prepared = True

                            if not already_prepared:
                                proactive_state_transfer(
                                    vehicle_id=vid,
                                    source_ctrl=current_ctrl,
                                    target_ctrl=predicted_ctrl,
                                    step=step
                                )

                        # AP changed
                        if prev_ap[vid] != ap_name:
                            old_ctrl = prev_ctrl[vid]
                            new_ctrl = current_ctrl

                            # ### MIGRATION DETECTED: COST & FAILURE EVALUATION ###
                            # AP changed AND the new AP belongs to a different
                            # controller -- this is a real migration, not just
                            # local roaming within the same controller's domain.
                            if old_ctrl != new_ctrl:

                                # proactive prepared state
                                prepared = False

                                if 'prepared_handover' in GLOBAL_STATE:
                                    if vid in GLOBAL_STATE['prepared_handover']:
                                        prepared = True

                                # cooldown
                                if vid in last_migration:
                                    if (step - last_migration[vid]) < MIGRATION_COOLDOWN:
                                        continue

                                migration_events += 1

                                # record migration step for global tracking
                                last_migration_step = step

                                # save per-vehicle migration step
                                last_migration[vid] = step

                                recent_migrations.append(step)

                                print(f"MIGRATION: {vid} {old_ctrl} -> {new_ctrl}")

                                # FAIRNESS FIX: migration failure probability must
                                # reflect the sync interval ACTUALLY in effect this
                                # step (= sync_interval), for every policy. Previously
                                # this used staleness_model (= last_interval), which is
                                # never updated for StaticPolicy and stayed frozen at
                                # its init value of 3 — giving the static baseline an
                                # artificially low fail_prob (0.11) while it actually
                                # synced at interval 15 (true fail_prob 0.35). Using
                                # sync_interval applies the same staleness->failure
                                # relationship to static, adaptive, DQN and DDQN alike,
                                # and matches the training env where fail_prob is
                                # computed from the current sync interval.
                                cost_mig, success = compute_migration_cost(avg_speed, sync_interval)

                                # proactive preparation reduces migration penalty
                                if prepared:
                                    cost_mig *= 0.4

                                migration_cost_step += cost_mig

                                if not success:
                                    migration_fail += 1

                            prev_ap[vid] = ap_name
                            prev_ctrl[vid] = new_ctrl

                            # cleanup prepared state
                            if 'prepared_handover' in GLOBAL_STATE:
                                if vid in GLOBAL_STATE['prepared_handover']:
                                    del GLOBAL_STATE['prepared_handover'][vid]

        # =========================
        # END OF STEP: HANDOVER RATE, JOINT COST, LOGGING
        # =========================

        if len(veh_ids) > 0:
            predicted_handover_rate = (predicted_handover_count / len(veh_ids))
        else:
            predicted_handover_rate = 0.0

        # per-step failures (delta from cumulative tracker)
        n_fail_step = migration_fail - prev_mig_fail
        prev_mig_fail = migration_fail

        # joint cost — thesis formula: C_total(t) = α/τ(t) + β·n_fail(t)
        joint_cost_step = compute_joint_cost(tau=sync_interval, n_fail=n_fail_step)

        # failure rate
        if migration_events > 0:
            failure_rate = (migration_fail / migration_events)
        else:
            failure_rate = 0

        # logging
        logger.log(
            f"{step},"
            f"{joint_cost_step:.4f},"
            f"{sync_cost_step:.4f},"
            f"{migration_cost_step:.4f},"
            f"{sync_interval},"
            f"{migration_events},"
            f"{migration_fail},"
            f"{failure_rate:.4f},"
            f"{len(veh_ids)},"
            f"{staleness_log:.4f},"
            f"{avg_speed:.4f},"
            f"{predicted_handover_rate:.5f}\n"
        )

        print(
            f"STEP={step} | "
            f"TAU={sync_interval} | "
            f"N_FAIL={n_fail_step} | "
            f"JOINT_COST={joint_cost_step:.4f}"
        )

        # carry joint cost to next step for RL state feature [9]
        prev_total_cost = joint_cost_step

        step += 1

        time.sleep(STEP_DELAY)

    # =========================
    # ACTION DISTRIBUTION (DQN / CR-DDQN)
    # =========================

    if label.startswith("dqn") or label.startswith("crddqn"):

        print()
        print("Action Distribution")

        total_actions = sum(action_counter.values())

        for k, v in action_counter.items():
            percentage = (v / total_actions) * 100 if total_actions > 0 else 0
            print(f"Interval {k}: {v} ({percentage:.2f}%)")

    # =========================
    # SAVE ACTION DISTRIBUTION
    # =========================

    if label.startswith("dqn") or label.startswith("crddqn"):
        pd.DataFrame([action_counter]).to_csv(f"results/{label}_actions.csv", index=False)

    # plot
    plot_results(f"results/{label}.csv", f"results/{label}.png")


# NOTE (2026-07-08): the extra RISK_LAMBDA=2.0 CR-DDQN comparison point
# (previously folded in here via EXTRA_LAMBDA/EXTRA_LAMBDA_SCENARIOS) has
# been REMOVED for simplification -- decided after the ALPHA/BETA/KAPPA/
# MIG_INTENSITY recalibration already restored genuine cross-scenario tau
# differentiation, which was the main open question this thesis needed to
# answer. CR-DDQN now only runs at RISK_LAMBDA=1.0 (config.RISK_LAMBDA),
# the apples-to-apples-with-DDQN operating point. See utils/ieee_style.py
# and utils/lambda_sweep_plot.py for related now-unused lambda-sweep
# infrastructure (kept in the repo but not part of the active pipeline).


def run():

    info("*** Running Experiments ***\n")

    for vc in VEHICLE_COUNTS:

        for label_speed, (vmin, vmax) in SPEED_CONFIG.items():

            for run_id in range(NUM_RUNS):
                # interval=15: represents a realistic "network-admin default" —
                # Fixed interval of 5 s — consistent with paper Section 4.1 and
                # representative of a practitioner choosing a moderate sync rate
                # without knowledge of the optimal trade-off. RL methods learn
                # to use longer intervals (tau=10-15) when migrations are sparse,
                # reducing sync overhead while keeping failure probability low.
                # NOTE (2026-07-08): DDQN removed from this SUMO/Mininet-WiFi
                # evaluation loop -- confirmed via grep that no active
                # analysis script (avg_interval.py, cost_breakdown.py,
                # action_distribution.py, cost_reduction.py, compare.py)
                # reads ddqn_*.csv anymore, so running it here was 18/90
                # (20%) of main.py's runtime for unused output. DDQN is
                # STILL trained via utils/multi_seed.py (cheap, synthetic)
                # for the DQN->DDQN->CR-DDQN ablation story in
                # results/multiseed_regret.csv -- only the expensive SUMO
                # evaluation of it is dropped, not the model itself.
                static_policy   = StaticPolicy(5)
                xgb_policy      = XGBPolicy()
                dqn_policy      = DQNPolicy()
                crddqn_policy   = CRDDQNPolicy()

                policies_this_run = [
                    (static_policy, f"static_{vc}_{label_speed}_run{run_id}"),
                    (xgb_policy,    f"xgb_{vc}_{label_speed}_run{run_id}"),
                    (dqn_policy,    f"dqn_{vc}_{label_speed}_run{run_id}"),
                    (crddqn_policy, f"crddqn_{vc}_{label_speed}_run{run_id}"),
                ]

                for policy, label in policies_this_run:

                    print(f"\n=== {label} ===\n")

                    # =========================
                    # BLOCK-DESIGN SEEDING & SUMO STARTUP
                    # =========================

                    # BLOCK-DESIGN SEEDING: reseed to the same value (run_id)
                    # before every policy within this run_id, so Static/XGB/
                    # DQN/DDQN all observe an IDENTICAL vehicle-speed
                    # realisation (set_vehicle_speeds draws from `random`)
                    # and SUMO's own internal stochastic elements are matched
                    # via --seed. Previously main.py never seeded, so each
                    # policy's run drew a different, unrepeatable trajectory
                    # even within the same run_id -- comparisons between
                    # methods were fully unpaired, wasting statistical power
                    # (per-run migration counts are small, ~18-60 events, so
                    # unpaired noise dominates real policy differences).
                    # Seeding by run_id turns run_id into a matched block:
                    # analyse results as PAIRED samples (diff per run_id)
                    # for a much more sensitive DQN-vs-DDQN comparison at the
                    # same NUM_RUNS.
                    random.seed(run_id)

                    start_sumo(num_vehicles=vc, seed=run_id)

                    # Reset per-vehicle max-speed assignment tracking for
                    # this fresh run -- see traci_manager.py's
                    # reset_speed_assignment() docstring (2026-07-22 fix).
                    reset_speed_assignment()

                    # Reset closed-loop density-maintenance state (route
                    # pool cache + spawn-ID counter) for this fresh run --
                    # see traci_manager.py's reset_density_maintenance()
                    # docstring (2026-07-24 fix).
                    reset_density_maintenance()

                    net, stations = create_network(vc)

                    GLOBAL_STATE['vehicle_controller_map'] = {}
                    GLOBAL_STATE['last_sync_step'] = 0

                    run_simulation(net, stations, policy, label, vmin, vmax, vc)

                    # =========================
                    # TEARDOWN
                    # =========================

                    traci.close()
                    net.stop()

                    # Allow OS to release ports and file descriptors before
                    # the next SUMO + Mininet-WiFi instance starts.
                    # Without this delay, the next run's controller port check
                    # (via telnet) may receive stale data from the previous
                    # process, causing a UnicodeDecodeError in Mininet.
                    import time as _time
                    _time.sleep(3)


if __name__ == '__main__':
    setLogLevel('info')
    run()
