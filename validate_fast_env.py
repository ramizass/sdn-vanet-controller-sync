"""
validate_fast_env.py -- Re-run the fast-environment validation described in
Modul 6, Bagian 5 ("Validasi: Membuktikan Lingkungan Cepat 'Jujur'") and
[Buku Tesis, hlm. 46], against the REVISED config.py (new grid's
MIG_INTENSITY/MIG_EXPONENT/ALPHA/BETA/KAPPA, once calibrate_mu_mig.py and
calibrate_alpha_beta_kappa.py have been run and pasted into config.py).

METHOD (unchanged from the original validation, just re-applied here):
  For each of the 6 (density, speed-label) scenarios, at a FIXED tau, run
  N_TRIALS independent SIMULATION_STEPS-step rollouts of SDNVANETEnv
  (env/sdn_env.py -- the synthetic/fast environment, NO SUMO needed) and
  compute:
    Biaya Empiris  = mean realised per-step joint cost across all trials
    Biaya Analitik = ALPHA/tau + BETA * mu_mig(density) * (P0 + KAPPA*tau)
                     (closed-form expectation of the same cost model)
    Error Relatif  = |Empiris - Analitik| / Analitik * 100%

This checks that SDNVANETEnv's realised stochastic cost is still
consistent with the closed-form cost model it is supposed to implement --
i.e. that the fast environment used for training (train_dqn.py etc.) is
still "jujur" (honest) after the grid/speed/MIG_INTENSITY/ALPHA/BETA/KAPPA
revision. It does NOT require SUMO, so it can run in any Python
environment (sandbox included) -- but its result is only meaningful AFTER
config.py holds real (not placeholder) MIG_INTENSITY/ALPHA/BETA/KAPPA.

A low error (the thesis's original run got ~2.3%) means: proceed to
training. A large error means: either the closed-form formula and the env
implementation have drifted apart (a bug), or MIG_INTENSITY/MIG_EXPONENT/
ALPHA/BETA/KAPPA in config.py are inconsistent with what env/sdn_env.py
actually computes -- check config.py's placeholder comments were fully
resolved (no stray "STATUS AS OF 2026-07-22 GRID REVISION" markers left)
before trusting training results.

Usage (from the sdn_vanet/ project root):
    python3 validate_fast_env.py
    python3 validate_fast_env.py --trials 2000   # tighter estimate, slower
"""

import argparse

import numpy as np

from config import (
    ALPHA, BETA, KAPPA, P0, MIG_INTENSITY, MIG_EXPONENT,
    VEHICLE_COUNTS, SPEED_CONFIG, SIMULATION_STEPS,
)
from env.sdn_env import SDNVANETEnv

FIXED_TAU = 5  # matches the original Modul 6 example (tau=5)


def analytical_cost(density, tau):
    mu = MIG_INTENSITY * ((density / 100.0) ** MIG_EXPONENT)
    fail_prob = min(1.0, P0 + KAPPA * tau)
    return ALPHA / tau + BETA * mu * fail_prob


def empirical_cost(density, speed, tau, n_trials, steps):
    """
    NOTE on per-step re-anchoring (fixed 2026-07-23): SDNVANETEnv.
    _update_environment() applies a bounded random walk to
    vehicle_density/avg_speed on every step() call, so a fixed scenario
    would otherwise drift away from (density, speed) over a rollout.

    The ORIGINAL fix (matching utils/policy_audit.py's "FIX (2026-07-12)"
    pattern) only re-pinned density/speed every MAX_STEPS steps, which
    is enough to stop UNBOUNDED drift but not enough for a genuinely
    FIXED-scenario comparison: within each MAX_STEPS window the random
    walk still runs freely. This was invisible on interior densities
    (50, 100) but produced an ~11% empirical-vs-analytical error
    specifically at density=150 -- because 150 is simultaneously
    VEHICLE_COUNTS's max AND vehicle_density's upper clip bound (see
    _update_environment(): `min(150, self.vehicle_density + change)`).
    A bounded random walk anchored exactly at its reflecting boundary has
    an asymmetric stationary distribution pulled below the boundary
    (verified numerically: mean realised density over a 100-step window
    anchored at 150 is ~147->~ lower over time, not 150), so the
    REALISED average mu_mig(density) ends up measurably below
    mu_mig(150) -- a validation-methodology artifact, not a bug in
    config.py's calibrated values or in step()'s cost formula.

    Fix: re-pin density/speed EVERY step (not just every MAX_STEPS), so
    this validation genuinely holds the scenario fixed, matching what
    the analytical closed form actually assumes.
    """
    from config import ACTION_SPACE

    action_idx = ACTION_SPACE.index(tau)

    env = SDNVANETEnv()
    per_trial_means = []
    for t in range(n_trials):
        env.reset()
        total = 0.0
        for i in range(steps):
            env.vehicle_density = density
            env.avg_speed = speed
            env.current_interval = tau
            _, reward, _, info = env.step(action_idx)
            total += info.get("joint_cost", -reward * 5)  # reward = -cost/5
        per_trial_means.append(total / steps)
    return float(np.mean(per_trial_means))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=1000,
                     help="independent trials per scenario (thesis used 1000)")
    ap.add_argument("--steps", type=int, default=None,
                     help="steps per trial (defaults to config.SIMULATION_STEPS)")
    args = ap.parse_args()
    steps = args.steps or SIMULATION_STEPS

    print(f"Validating fast env: tau={FIXED_TAU}, {args.trials} trials x {steps} steps/scenario")
    print(f"Current config.py: ALPHA={ALPHA}, BETA={BETA}, KAPPA={KAPPA}, "
          f"MIG_INTENSITY={MIG_INTENSITY}, MIG_EXPONENT={MIG_EXPONENT}\n")

    header = f"{'density':>8} {'speed':>7} | {'analitik':>10} {'empiris':>10} {'error%':>8}"
    print(header)
    print("-" * len(header))

    worst_error = 0.0
    for density in VEHICLE_COUNTS:
        for speed_label, (vmin, vmax) in SPEED_CONFIG.items():
            mid_speed = (vmin + vmax) / 2
            analitik = analytical_cost(density, FIXED_TAU)
            empiris = empirical_cost(density, mid_speed, FIXED_TAU, args.trials, steps)
            error_pct = abs(empiris - analitik) / analitik * 100.0
            worst_error = max(worst_error, error_pct)
            flag = "" if error_pct < 10.0 else "  <-- CHECK"
            print(f"{density:8d} {speed_label:>7} | {analitik:10.4f} {empiris:10.4f} "
                  f"{error_pct:7.2f}%{flag}")

    print(f"\nWorst-case error across all scenarios: {worst_error:.2f}%")
    if worst_error < 10.0:
        print("VERDICT: fast environment is consistent with the closed-form cost")
        print("model (comparable to the thesis's original ~2.3%% figure) -- safe to")
        print("proceed to training (task #20).")
    else:
        print("VERDICT: error is larger than expected -- before training, check that")
        print("config.py's ALPHA/BETA/KAPPA/MIG_INTENSITY/MIG_EXPONENT placeholders")
        print("were actually replaced with calibrate_mu_mig.py /")
        print("calibrate_alpha_beta_kappa.py's outputs, and that env/sdn_env.py's")
        print("step() reward/cost computation was not otherwise changed.")


if __name__ == "__main__":
    main()