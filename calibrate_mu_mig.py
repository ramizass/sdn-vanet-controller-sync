"""
calibrate_mu_mig.py -- Re-fit the migration-intensity power law
mu_mig(n) = MIG_INTENSITY * (n/100)^exponent against REAL migration counts
observed on the REVISED 6x6/1000x1000m grid (2026-07-22 monitoring-defense
revision), replacing the current PLACEHOLDER values in config.py
(MIG_INTENSITY=0.032, exponent=0.7 -- both carried over unchanged from the
OLD 5x5/800x800m grid's 2026-07-08 calibration).

REQUIRES SUMO + Mininet-WiFi + Ryu. This CANNOT run in a sandbox without
those binaries -- run it on your own machine, in the same environment
where main.py already runs successfully.

--------------------------------------------------------------------------
METHODOLOGY (mirrors the original 2026-07-08 recalibration described in
config.py's "RECALIBRATION (2026-07-08) -- PRAGMATIC, NOT LITERATURE-DERIVED"
comment block, applied fresh to the new grid):

  1. For each density n in VEHICLE_COUNTS (50, 100, 150), run N_SEEDS
     independent 500-step SUMO/Mininet-WiFi simulations (StaticPolicy,
     fixed sync interval -- migration events are a property of vehicle
     movement and AP/domain-boundary crossings only, NOT of tau, so the
     policy used here does not bias the measurement).
  2. Count real migration_events per run (using the EXACT same
     AP-handover / domain-crossing detection logic as main.py, copied
     verbatim from main.py's run_simulation() so the definition of
     "migration" is identical to what the RL agents are ultimately
     evaluated against).
  3. Average migration_events/500 across seeds -> realised mu_mig(n) per
     density.
  4. Fit mu_mig(n) = a * (n/100)^b via log-log linear regression (least
     squares on log(mu) vs log(n/100)) across the 3 density points.
  5. Write results/calibration_mu_mig.json with the fitted (a, b) and the
     raw per-density measurements, for calibrate_alpha_beta_kappa.py and
     for manual entry into config.py.

Speed is NOT swept here: the 2026-07-08 finding on the old grid was "no
measurable speed effect on migration frequency" (config.py, MIG_INTENSITY
comment) -- crossing a domain boundary depends on a vehicle's ROUTE, not
directly on its speed, given routes are pre-generated independent of
speed. This run reuses that finding as a working assumption; if you want
to re-check it on the new grid, set SWEEP_SPEED=True below (doubles
runtime: runs every density at both SPEED_CONFIG['low'] and ['high']
midpoints instead of just one arbitrary speed).
--------------------------------------------------------------------------

Usage (from the sdn_vanet/ project root, after regenerate_network.sh and
generate_routes.py have produced the new grid + NEW route files):

    python3 calibrate_mu_mig.py

Runtime: N_SEEDS(5) x len(VEHICLE_COUNTS)(3) x 500 steps x STEP_DELAY(0.05s)
        ~= 5 x 3 x 25s (SUMO overhead included) -- roughly 15-25 minutes.
Set N_SEEDS lower (e.g. 3) for a faster, noisier first pass.
"""

import json
import os
import random
import time

import traci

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
)
from simulation.synchronization import GLOBAL_STATE
from policies.static_policy import StaticPolicy

from config import VEHICLE_COUNTS, SPEED_CONFIG, SIMULATION_STEPS, AP_TO_CONTROLLER

N_SEEDS = 2              # REDUCED 2026-07-24 from 5 -> 2 under severe time
                          # pressure (each SUMO run now takes far longer
                          # since the closed-loop density fix sustains many
                          # more concurrent Mininet-WiFi stations than
                          # before). Pragmatic engineering trade-off (case
                          # (c), not literature-derived) -- weakens the
                          # mu_mig fit's statistical confidence (2 samples/
                          # density instead of 5); report this explicitly
                          # as a limitation, do not present the fit as if
                          # it had the original sample size.
SWEEP_SPEED = False       # set True to re-check the "no speed effect" assumption
FIXED_TAU = 5             # arbitrary -- migration counting does not depend on tau
MIGRATION_COOLDOWN = 0    # match main.py's config.MIGRATION_COOLDOWN if it is > 0


def count_migrations(num_vehicles, seed, vmin, vmax):
    """Run one 500-step SUMO/Mininet-WiFi episode, return realised migration count.

    Migration-detection logic copied verbatim from main.py::run_simulation()
    (the AP-changed / controller-changed / cooldown block), stripped of cost
    and RL-policy code -- only the counting matters here.
    """
    random.seed(seed)
    start_sumo(num_vehicles=num_vehicles, seed=seed)
    reset_speed_assignment()  # fresh run -- see traci_manager.py (2026-07-22 fix)
    reset_density_maintenance()  # fresh run -- see traci_manager.py (2026-07-24 fix)
    net, stations = create_network(num_vehicles)

    GLOBAL_STATE['vehicle_controller_map'] = {}
    GLOBAL_STATE['last_sync_step'] = 0

    policy = StaticPolicy(FIXED_TAU)

    prev_ap = {}
    prev_ctrl = {}
    last_migration = {}
    migration_events = 0
    step = 0

    while step < SIMULATION_STEPS:
        traci.simulationStep()
        maintain_vehicle_density(num_vehicles)  # 2026-07-24 fix -- see
        # traci_manager.py's module docstring: without this, realised
        # concurrent vehicle count drifted far below num_vehicles (Little's
        # Law), so the mu_mig fit this script produces would be calibrated
        # against the wrong density even though the label said num_vehicles.
        veh_ids, vehicle_map = update_positions(stations)
        active_set = set(veh_ids)

        prev_ctrl = {vid: ctrl for vid, ctrl in prev_ctrl.items() if vid in active_set}
        prev_ap = {vid: ap for vid, ap in prev_ap.items() if vid in active_set}

        set_vehicle_speeds(veh_ids, vmin, vmax)

        for vid in veh_ids:
            if vid not in vehicle_map:
                continue
            sta = vehicle_map[vid]
            if not sta.wintfs:
                continue
            intf = sta.wintfs[0]
            current_ap = intf.associatedTo
            if not current_ap:
                continue
            ap_name = current_ap.node.name
            current_ctrl = AP_TO_CONTROLLER[ap_name]

            if vid not in prev_ap:
                prev_ap[vid] = ap_name
                prev_ctrl[vid] = current_ctrl
                continue

            if prev_ap[vid] != ap_name:
                old_ctrl = prev_ctrl[vid]
                new_ctrl = current_ctrl
                if old_ctrl != new_ctrl:
                    if vid in last_migration and (step - last_migration[vid]) < MIGRATION_COOLDOWN:
                        continue
                    migration_events += 1
                    last_migration[vid] = step
                    print(f"  MIGRATION: {vid} {old_ctrl} -> {new_ctrl} (step {step})")
                prev_ap[vid] = ap_name
                prev_ctrl[vid] = new_ctrl

        step += 1

    traci.close()
    net.stop()
    time.sleep(3)  # let ports/fds release before the next run, same as main.py

    return migration_events


def fit_power_law(densities, mus):
    """Least-squares fit of mu = a*(n/100)^b via log-log linear regression."""
    import math
    xs = [math.log(n / 100.0) for n in densities]
    ys = [math.log(m) for m in mus]
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den = sum((x - mean_x) ** 2 for x in xs)
    b = num / den if den != 0 else 0.0
    log_a = mean_y - b * mean_x
    a = math.exp(log_a)
    return a, b


def run():
    speed_points = list(SPEED_CONFIG.items()) if SWEEP_SPEED else [
        ("mid", ((SPEED_CONFIG["low"][0] + SPEED_CONFIG["high"][1]) / 2,) * 2)
    ]

    results = {"per_density": {}, "raw_runs": []}

    for vc in VEHICLE_COUNTS:
        for speed_label, (vmin, vmax) in speed_points:
            counts = []
            for seed in range(N_SEEDS):
                info(f"*** density={vc} speed={speed_label} seed={seed} ***\n")
                n = count_migrations(vc, seed, vmin, vmax)
                counts.append(n)
                results["raw_runs"].append({
                    "density": vc, "speed_label": speed_label, "seed": seed,
                    "migration_events": n,
                })
                print(f"  -> {n} migrations / {SIMULATION_STEPS} steps "
                      f"(mu_mig~{n / SIMULATION_STEPS:.5f})")
            mean_mu = (sum(counts) / len(counts)) / SIMULATION_STEPS
            key = f"{vc}_{speed_label}"
            results["per_density"].setdefault(vc, {})[speed_label] = mean_mu
            print(f"=== density={vc} speed={speed_label}: mean mu_mig = {mean_mu:.5f} "
                  f"(n={N_SEEDS} seeds, counts={counts}) ===\n")

    # fit against the mid-speed (or "low", arbitrarily, if SWEEP_SPEED) points
    fit_speed_label = "mid" if not SWEEP_SPEED else "low"
    densities = sorted(results["per_density"].keys())
    mus = [results["per_density"][d][fit_speed_label] for d in densities]

    a, b = fit_power_law(densities, mus)
    results["fit"] = {"MIG_INTENSITY": a, "exponent": b, "fit_speed_label": fit_speed_label}

    print("=" * 60)
    print(f"FITTED: mu_mig(n) = {a:.5f} * (n/100)^{b:.3f}")
    print("=" * 60)
    print("Compare against predictions at each density:")
    for d, mu in zip(densities, mus):
        pred = a * (d / 100.0) ** b
        print(f"  n={d:3d}: observed={mu:.5f}  fitted={pred:.5f}")

    os.makedirs("results", exist_ok=True)
    with open("results/calibration_mu_mig.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved -> results/calibration_mu_mig.json")
    print("\nNext: paste MIG_INTENSITY into config.py's MIGRATION FAILURE MODEL")
    print("section, and the exponent into the mu_mig formula (search for")
    print("'(n / 100.0) ** 0.7' in env/sdn_env.py, metrics-adjacent policy")
    print("files, and utils/policy_audit.py -- then run")
    print("calibrate_alpha_beta_kappa.py next.")


if __name__ == "__main__":
    setLogLevel("info")
    run()
