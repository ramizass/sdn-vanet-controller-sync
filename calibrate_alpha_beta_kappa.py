"""
calibrate_alpha_beta_kappa.py -- Grid-search BETA and KAPPA (ALPHA held
fixed at 0.3, matching the original 2026-07-08 protocol) so the joint cost
model C_total(t) = ALPHA/tau + BETA*n_fail gives a GENUINELY
density-differentiated optimal tau across VEHICLE_COUNTS, re-validated
against the new 6x6/1000x1000m grid's MIG_INTENSITY/MIG_EXPONENT.

Reproduces the same two-stage protocol documented in config.py's
"RECALIBRATION (2026-07-08) -- PRAGMATIC, NOT LITERATURE-DERIVED" comment:

  Stage 1 (fast, analytical): for a coarse (BETA, KAPPA) grid, compute the
  CONTINUOUS-relaxation optimum tau*(d) = sqrt(ALPHA / (BETA*mu_mig(d)*KAPPA))
  for each density d in VEHICLE_COUNTS, snap to the nearest ACTION_SPACE
  value, and score candidates by whether the three densities map to
  DISTINCT (or at least non-increasing) discrete actions. This narrows
  ~1600 combinations down to a shortlist -- it is only a rough guide
  because ACTION_SPACE's uneven spacing near {8,10,15} makes the true
  discrete optimum sensitive to curvature the continuous formula ignores
  (this mismatch is exactly what caused the original manual search to
  need Stage 2).

  Stage 2 (slower, exact): for the shortlisted candidates, run a real
  Monte-Carlo evaluation (Poisson migration draws, linear fail_prob,
  MC_EPISODES trials x MC_STEPS steps per (density, tau)) -- the same
  discrete-cost evaluation utils/policy_audit.py::mc_cost() performs --
  and pick the candidate whose MC-optimal tau differs across all three
  densities with the largest minimum margin (best-minus-second-best cost
  gap), which is what actually determines whether a trained agent can
  reliably learn to prefer one tau over another.

This is a PRAGMATIC ENGINEERING CALIBRATION, not something derived from
migration-synchronization literature -- report it as such (see CLAUDE.md's
"Literature Justification Requirement"). The search only restores
cross-scenario differentiation within the EXISTING ACTION_SPACE and
ALPHA=0.3; it does not claim BETA/KAPPA have a "true" value.

No SUMO/Mininet needed -- runs entirely against the synthetic cost model,
so this CAN run anywhere Python is available (sandbox included). However,
its result is only as good as MIG_INTENSITY/MIG_EXPONENT: run
calibrate_mu_mig.py FIRST (on your machine, with SUMO) and update
config.py, or pass --mig-intensity/--mig-exponent explicitly, before
trusting the recommendation for the thesis's final numbers.

Usage (from the sdn_vanet/ project root):
    python3 calibrate_alpha_beta_kappa.py
    python3 calibrate_alpha_beta_kappa.py --mig-intensity 0.0281 --mig-exponent 0.64
    python3 calibrate_alpha_beta_kappa.py --quick     # smaller grid, faster smoke test
"""

import argparse
import itertools
import json
import os
import random

import numpy as np

from config import ALPHA, VEHICLE_COUNTS, ACTION_SPACE, P0


def mu_mig(density, mig_intensity, mig_exponent):
    return mig_intensity * ((density / 100.0) ** mig_exponent)


def continuous_tau_star(density, beta, kappa, mig_intensity, mig_exponent):
    mu = max(mu_mig(density, mig_intensity, mig_exponent), 1e-9)
    return (ALPHA / (beta * mu * kappa)) ** 0.5


def snap_to_action(tau_cont):
    return min(ACTION_SPACE, key=lambda t: abs(t - tau_cont))


def stage1_shortlist(beta_grid, kappa_grid, mig_intensity, mig_exponent, top_n=25):
    candidates = []
    for beta, kappa in itertools.product(beta_grid, kappa_grid):
        actions = [snap_to_action(continuous_tau_star(d, beta, kappa, mig_intensity, mig_exponent))
                   for d in VEHICLE_COUNTS]
        n_distinct = len(set(actions))
        # score: prefer full differentiation (3 distinct actions), then
        # prefer non-increasing tau as density rises (matches the physical
        # intuition that denser traffic should sync more often, not less)
        monotone = all(actions[i] >= actions[i + 1] for i in range(len(actions) - 1))
        score = n_distinct * 10 + (5 if monotone else 0)
        candidates.append((score, beta, kappa, tuple(actions)))
    candidates.sort(key=lambda c: -c[0])
    # de-duplicate by (actions) pattern, keep variety across beta/kappa magnitude
    seen_patterns = {}
    shortlist = []
    for score, beta, kappa, actions in candidates:
        if score < 20:  # require at least full 3-way differentiation
            continue
        seen_patterns.setdefault(actions, []).append((beta, kappa))
        if len(shortlist) < top_n:
            shortlist.append((beta, kappa, actions))
    return shortlist


def mc_cost(density, tau, beta, kappa, mig_intensity, mig_exponent,
            episodes, steps, seed):
    rng = np.random.default_rng(seed)
    mu = mu_mig(density, mig_intensity, mig_exponent)
    fail_prob = min(1.0, P0 + kappa * tau)
    totals = []
    for _ in range(episodes):
        tot = 0.0
        for _ in range(steps):
            n_arrivals = rng.poisson(mu)
            n_fail = rng.binomial(n_arrivals, fail_prob) if n_arrivals > 0 else 0
            tot += ALPHA / tau + beta * n_fail
        totals.append(tot / steps)
    return float(np.mean(totals))


def stage2_validate(shortlist, mig_intensity, mig_exponent, episodes, steps, seed):
    results = []
    for beta, kappa, _ in shortlist:
        row_per_density = {}
        min_margin = float("inf")
        best_taus = []
        for d in VEHICLE_COUNTS:
            costs = {t: mc_cost(d, t, beta, kappa, mig_intensity, mig_exponent,
                                 episodes, steps, seed) for t in ACTION_SPACE}
            ranked = sorted(costs.items(), key=lambda kv: kv[1])
            best_tau, best_cost = ranked[0]
            second_cost = ranked[1][1]
            margin = second_cost - best_cost
            min_margin = min(min_margin, margin)
            best_taus.append(best_tau)
            row_per_density[d] = {"costs": costs, "best_tau": best_tau, "margin": margin}
        n_distinct = len(set(best_taus))
        results.append({
            "beta": beta, "kappa": kappa,
            "best_taus": best_taus, "n_distinct": n_distinct,
            "min_margin": min_margin, "per_density": row_per_density,
        })
    # prefer full differentiation, then largest worst-case margin (most robust
    # to seed-to-seed training noise -- directly addresses config.py's
    # "margins are modest" caveat from the original 2026-07-08 calibration)
    results.sort(key=lambda r: (-r["n_distinct"], -r["min_margin"]))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mig-intensity", type=float, default=None,
                     help="override config.py's MIG_INTENSITY (use the fit from "
                          "calibrate_mu_mig.py once available)")
    ap.add_argument("--mig-exponent", type=float, default=None,
                     help="override config.py's MIG_EXPONENT")
    ap.add_argument("--quick", action="store_true",
                     help="smaller grid + fewer MC episodes, for a fast smoke test")
    args = ap.parse_args()

    mig_intensity = args.mig_intensity
    mig_exponent = args.mig_exponent
    source = "CLI override"
    if mig_intensity is None or mig_exponent is None:
        # prefer a fresh SUMO-based fit if calibrate_mu_mig.py has already run
        fit_path = "results/calibration_mu_mig.json"
        if os.path.exists(fit_path):
            with open(fit_path) as f:
                fit = json.load(f)["fit"]
            mig_intensity = mig_intensity or fit["MIG_INTENSITY"]
            mig_exponent = mig_exponent or fit["exponent"]
            source = f"results/calibration_mu_mig.json (fitted {fit_path})"
        else:
            from config import MIG_INTENSITY, MIG_EXPONENT
            mig_intensity = mig_intensity or MIG_INTENSITY
            mig_exponent = mig_exponent or MIG_EXPONENT
            source = "config.py PLACEHOLDER (calibrate_mu_mig.py has not been run yet)"

    print(f"Using MIG_INTENSITY={mig_intensity:.5f}, MIG_EXPONENT={mig_exponent:.3f} "
          f"(source: {source})")
    if "PLACEHOLDER" in source:
        print("  WARNING: these are still the OLD grid's fitted values. Results below")
        print("  are a preview only -- re-run after calibrate_mu_mig.py finishes on")
        print("  the new grid for numbers you can cite in the thesis.\n")

    if args.quick:
        beta_grid = np.round(np.arange(0.5, 5.01, 0.5), 2)
        kappa_grid = np.round(np.arange(0.01, 0.081, 0.01), 4)
        episodes, steps = 20, 150
    else:
        beta_grid = np.round(np.arange(0.5, 5.01, 0.1), 2)
        kappa_grid = np.round(np.arange(0.01, 0.081, 0.002), 4)
        episodes, steps = 100, 500

    print(f"Stage 1 (analytical shortlist): {len(beta_grid)} x {len(kappa_grid)} = "
          f"{len(beta_grid) * len(kappa_grid)} combinations...")
    shortlist = stage1_shortlist(beta_grid, kappa_grid, mig_intensity, mig_exponent)
    print(f"  -> {len(shortlist)} candidates fully differentiate all 3 densities")
    if not shortlist:
        print("  No candidate found in this grid -- widen beta_grid/kappa_grid.")
        return

    print(f"\nStage 2 (Monte-Carlo validation, {episodes} episodes x {steps} steps "
          f"per density x tau)...")
    random.seed(42)
    results = stage2_validate(shortlist, mig_intensity, mig_exponent, episodes, steps, seed=42)

    print("\n" + "=" * 78)
    print("TOP CANDIDATES (ranked: full differentiation first, then largest worst-case margin)")
    print("=" * 78)
    header = f"{'BETA':>6} {'KAPPA':>7} | " + " | ".join(f"n={d:<3}" for d in VEHICLE_COUNTS) + f" | min_margin"
    print(header)
    print("-" * len(header))
    for r in results[:10]:
        taus = " | ".join(f"tau={t:<2}" for t in r["best_taus"])
        print(f"{r['beta']:6.2f} {r['kappa']:7.4f} | {taus} | {r['min_margin']:.4f}")

    best = results[0]
    print("\n" + "=" * 78)
    print(f"RECOMMENDED: BETA = {best['beta']}, KAPPA = {best['kappa']}")
    print(f"  -> tau*(n=50)={best['best_taus'][0]}, tau*(n=100)={best['best_taus'][1]}, "
          f"tau*(n=150)={best['best_taus'][2]}  (worst-case margin {best['min_margin']:.4f})")
    print("=" * 78)

    os.makedirs("results", exist_ok=True)
    out = {
        "mig_intensity": mig_intensity, "mig_exponent": mig_exponent,
        "source": source, "top10": results[:10],
        "recommended": {"beta": best["beta"], "kappa": best["kappa"],
                         "best_taus": best["best_taus"], "min_margin": best["min_margin"]},
    }
    with open("results/calibration_alpha_beta_kappa.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print("\nSaved -> results/calibration_alpha_beta_kappa.json")
    print("\nNext: paste BETA/KAPPA into config.py (BETA near 'JOINT COST FORMULA")
    print("WEIGHTS', KAPPA near 'MIGRATION FAILURE MODEL'), remove the")
    print("'STATUS AS OF 2026-07-22 GRID REVISION' placeholder comments, then run")
    print("validate_fast_env.py to confirm the fast env still matches the analytical")
    print("model before retraining (train_dqn.py / train_ddqn.py / train_crddqn.py /")
    print("train_xgb.py, or utils/multi_seed.py for the full multi-seed protocol).")


if __name__ == "__main__":
    main()
