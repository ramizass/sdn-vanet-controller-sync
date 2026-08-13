"""
train_xgb.py — XGBoost baseline training for DDQN comparison.

Label generation strategy: empirical Monte Carlo (MC) optimal tau.
For each sampled state, the optimal discrete tau is determined by
averaging the realised per-step cost over a WINDOW_STEPS-step window,
repeated MC_EPISODES times, at fixed (density, speed) for every tau in
ACTION_SPACE, then picking the tau with the lowest mean per-step cost:

    tau* = argmin_{tau} (1/MC_EPISODES) * sum_e (1/WINDOW_STEPS) * sum_k C_total(tau, k)

where C_total(tau, k) = alpha/tau + beta * n_fail_k is the stochastic
realised cost at step k (no closed-form parameters used).

WHY MC instead of analytical labels:
  The original design labelled with the closed-form expected-cost
  minimiser (compute_optimal_tau_analytical), which required direct
  access to MIG_INTENSITY, KAPPA, P0, ALPHA, BETA — essentially giving
  XGBoost the answer from the formula. DQN and DDQN have NO access to
  these parameters; they discover the optimum from stochastic rewards.
  Using MC labels puts XGB on equal footing: it learns from the same
  kind of environment experience as the RL agents, making the offline-
  supervised vs online-RL comparison genuinely apple-to-apple.

WHY a multi-step WINDOW instead of a single env step (fixed 2026-07):
  Migration events are rare per step: mu_mig = MIG_INTENSITY*(n/100)^2*
  sqrt(v/17.5) is typically 0.02-0.16, so a single env.step() almost
  never realises a migration. With the previous N_MC=30 *single-step*
  trials, the failure channel (beta*n_fail) was essentially zero-mean
  noise that rarely fired, so the empirical argmin collapsed to
  argmin(alpha/tau) = tau_max for every sampled state regardless of
  density/speed (verified: the resulting classifier predicted tau=15 in
  100% of evaluation steps across all six SUMO scenarios). Averaging
  the realised cost over a WINDOW_STEPS-step window per trial gives each
  trial WINDOW_STEPS times more exposure to migration events, matching
  the multi-step exposure already used by utils.policy_audit.mc_cost()
  — the same criterion used to select the best DQN/DDQN checkpoints —
  so all three methods are now compared on equivalent footing.

XGBoost is used as the supervised ML baseline because it represents
the state-of-practice ensemble boosting method. Being trained offline,
it cannot adapt its policy during evaluation — the key limitation that
online RL (DQN / DDQN) overcomes.
"""

import os
import sys
import numpy as np
import joblib

from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from env.sdn_env import SDNVANETEnv
from metrics.cost import compute_migration_cost, compute_joint_cost

# ─── Label generation ────────────────────────────────────────────────────────

# Kept for reference / audit only — NOT used for training labels.
def compute_optimal_tau_analytical(density, avg_speed):
    """
    Closed-form optimal tau (reference only, not used for XGB labels).
    Requires direct access to MIG_INTENSITY, KAPPA, P0, ALPHA, BETA.
    """
    mu_mig = MIG_INTENSITY * ((density / 100.0) ** MIG_EXPONENT)  # recalibrated 2026-07-08
    mu_mig = max(mu_mig, 1e-9)
    min_cost, best_tau = float('inf'), ACTION_SPACE[0]
    for tau in ACTION_SPACE:
        expected_cost = ALPHA / tau + BETA * mu_mig * (P0 + KAPPA * tau)
        if expected_cost < min_cost:
            min_cost = expected_cost
            best_tau = tau
    return best_tau


WINDOW_STEPS = 50   # steps per MC trial (exposes rare migration events)
MC_EPISODES  = 30   # independent trials per (tau, state) — balances accuracy vs speed


def compute_empirical_optimal_tau(density, avg_speed, risk_lambda=1.0):
    """
    Determine the best tau empirically: for each tau in ACTION_SPACE, run
    MC_EPISODES independent trials of WINDOW_STEPS steps each at fixed
    (density, speed), accumulate the realised cost
    C_total = alpha/tau + risk_lambda*beta*n_fail per step, and return the
    tau with the lowest mean per-step cost.

    Uses only the stochastic migration model (Poisson arrivals, linear
    failure probability) via compute_migration_cost/compute_joint_cost —
    no closed-form expected-cost shortcut — mirroring the information
    available to DQN and DDQN, and matching the multi-step exposure
    window used by utils.policy_audit.mc_cost() (the criterion already
    used to select the best DQN/DDQN checkpoints), so all three methods
    are compared fairly.

    risk_lambda (added 2026-08-01): weight on the failure term, passed
    straight through to compute_joint_cost's own risk_lambda parameter
    (see metrics/cost.py -- the SAME parameter CR-DDQN's decision rule
    Q_total = Q_cost + risk_lambda*Q_risk and the checkpoint-regret audit
    already use). Labelling XGBoost at risk_lambda=1.0 (the default)
    reproduces the original apples-to-apples comparison against the
    unweighted joint_cost metric. Labelling at a different risk_lambda
    (e.g. 2.0, matching a deployed CR-DDQN checkpoint) answers a
    different, narrower question: "if XGBoost is told to weigh failures
    the same way CR-DDQN does, does it still beat CR-DDQN?" -- it is NOT
    a claim that risk_lambda=1.0 was an unfair choice for the headline
    XGBoost baseline; the headline comparison stays at risk_lambda=1.0.
    """
    mu_mig = MIG_INTENSITY * ((density / 100.0) ** MIG_EXPONENT)  # recalibrated 2026-07-08

    best_tau, best_avg_cost = ACTION_SPACE[0], float('inf')

    for tau in ACTION_SPACE:
        episode_costs = []
        for _ in range(MC_EPISODES):
            total = 0.0
            for _ in range(WINDOW_STEPS):
                num_migrations = np.random.poisson(mu_mig)
                n_fail = sum(
                    0 if compute_migration_cost(avg_speed, tau)[1] else 1
                    for _ in range(num_migrations)
                )
                total += compute_joint_cost(tau, n_fail, risk_lambda=risk_lambda)
            episode_costs.append(total / WINDOW_STEPS)

        avg_cost = float(np.mean(episode_costs))
        if avg_cost < best_avg_cost:
            best_avg_cost = avg_cost
            best_tau = tau

    return best_tau


def generate_training_data(n_samples=5000, seed=42, risk_lambda=1.0):
    """
    Sample n_samples random states from SDNVANETEnv and determine the
    optimal tau for each via Monte Carlo (empirical, not analytical).

    Each sample costs len(ACTION_SPACE) * MC_EPISODES * WINDOW_STEPS =
    6 * 30 * 50 = 9000 stochastic migration draws (~40ms), all in pure
    Python/NumPy -- no SUMO/Mininet overhead, so 5000 samples take a
    few minutes.

    Returns
    -------
    X : ndarray (n_samples, 10) -- normalised state vectors
    y : ndarray (n_samples,)   -- empirically-optimal tau labels (int)
    """
    np.random.seed(seed)
    env = SDNVANETEnv()

    X, y = [], []

    for i in range(n_samples):
        if (i + 1) % 500 == 0:
            print(f"      ... {i+1}/{n_samples} samples labelled", flush=True)

        state   = env.reset()
        density = env.vehicle_density
        speed   = env.avg_speed

        optimal_tau = compute_empirical_optimal_tau(density, speed, risk_lambda=risk_lambda)

        X.append(state)
        y.append(optimal_tau)

    return np.array(X, dtype=np.float32), np.array(y, dtype=int)


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--risk-lambda", type=float, default=1.0,
        help="Weight on the failure term used when Monte-Carlo-labelling "
             "the optimal tau per state (default 1.0 = original headline "
             "baseline, unweighted joint_cost). Pass e.g. 2.0 to label "
             "XGBoost with the same risk weighting a CR-DDQN checkpoint "
             "was trained/deployed at, for a same-objective comparison. "
             "risk_lambda=1.0 always writes to the original "
             "models/xgb_model.pkl path so the headline baseline is never "
             "overwritten by a sweep run; any other value writes to "
             "models/xgb_l<risk_lambda>_model.pkl instead."
    )
    args = ap.parse_args()
    risk_lambda = args.risk_lambda

    print("=" * 57)
    print("  XGBoost Baseline Training -- DDQN Thesis Comparison")
    print(f"  risk_lambda = {risk_lambda:g}")
    print("=" * 57)

    # 1. Generate data
    print("\n[1/3] Generating training data (5,000 samples × 9,000 MC steps each)...")
    print(f"      [MC labelling at risk_lambda={risk_lambda:g}; "
          f"no analytical parameters used]")
    X, y = generate_training_data(n_samples=5000, seed=42, risk_lambda=risk_lambda)

    unique, counts = np.unique(y, return_counts=True)
    print(f"      Samples: {len(X)}")
    print(f"      Label distribution:")
    for tau, cnt in zip(unique, counts):
        print(f"        tau={tau:2d}s: {cnt:5d} ({cnt/len(y)*100:.1f}%)")

    # XGBoost requires integer class indices starting from 0
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # 2. Train XGBoost
    print("\n[2/3] Training XGBoost classifier...")
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mlogloss',
        use_label_encoder=False,
        verbosity=0
    )

    # 5-fold stratified cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(xgb, X, y_enc, cv=cv, scoring='accuracy')
    print(f"      CV accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    # Final fit on full dataset
    xgb.fit(X, y_enc)
    train_acc = (xgb.predict(X) == y_enc).mean()
    print(f"      Train accuracy: {train_acc:.4f}")

    print("\n      Classification report (train set):")
    print(classification_report(y_enc, xgb.predict(X),
                                 target_names=[f"tau={t}s" for t in unique]))

    # 3. Save model + label encoder together
    os.makedirs('models', exist_ok=True)
    if risk_lambda == 1.0:
        model_path = 'models/xgb_model.pkl'
    else:
        model_path = f'models/xgb_l{risk_lambda:g}_model.pkl'
    joblib.dump({'model': xgb, 'label_encoder': le}, model_path)
    print(f"\n[3/3] Model saved -> {model_path}")
    if risk_lambda == 1.0:
        print("\nDone. Run main.py to evaluate XGBoost baseline alongside DQN and DDQN.")
    else:
        print(f"\nDone. Run main_xgb_lambda_sweep_eval.py --lambdas {risk_lambda:g} "
              f"to evaluate this checkpoint through real SUMO/Mininet-WiFi.")