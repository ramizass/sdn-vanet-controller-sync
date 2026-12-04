# utils/policy_audit.py
#
# Post-training sanity check for the trained DQN / DDQN policies.
#
# It answers: "Given a fixed traffic regime (density, speed), what interval does
# the GREEDY policy choose, and how close is the resulting expected cost to the
# Monte-Carlo optimum for that regime?"
#
# Health is judged by REGRET vs the per-scenario MC optimum (how much more the
# policy costs than the best fixed interval), plus the share of dominated
# actions (tau in {2,3}, which are never optimal). Regret is a far more
# meaningful quality measure than a crude "mean tau must drop" heuristic,
# because at high density the cost curve is nearly flat near the optimum.
#
# No SUMO/Mininet required (uses the synthetic SDNVANETEnv). Needs torch.
# Run from the project root:  python3 -m utils.policy_audit

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    ALPHA, BETA, KAPPA, MIG_INTENSITY, MIG_EXPONENT, ACTION_SPACE, mu_mig_model,
    SCENARIO_SPEED_LOW, SCENARIO_SPEED_HIGH,
    STATE_SIZE, ACTION_SIZE, MAX_STEPS,
)
from metrics.cost import compute_migration_cost, compute_joint_cost
from env.sdn_env import SDNVANETEnv

# Speeds updated 2026-07-22 (grid revision): old values (7.5, 20.0 m/s) were
# the midpoints of the ORIGINAL SPEED_CONFIG ranges (5-10, 15-25), which the
# examiner flagged as unrealistic and which config.py no longer uses. Using
# the new SPEED_CONFIG midpoints (3.5, 7.0 m/s -- see config.py) here matters
# functionally, not just cosmetically: build_mc_table()/mc_cost() only feed
# `speed` into compute_migration_cost() for the failure-probability draw, and
# every checkpoint-selection call (greedy_mean_regret, greedy_mean_regret_dual,
# audit_policy, multi_seed.py) scores policies against THESE fixed scenarios --
# stale speeds would silently score checkpoints against a traffic regime the
# agent will never actually see post-revision.
SCENARIOS = [
    # [v2] measured mean speeds instead of the midpoints of the speed ranges
    (50, SCENARIO_SPEED_LOW, "50-low"),  (50, SCENARIO_SPEED_HIGH, "50-high"),
    (100, SCENARIO_SPEED_LOW, "100-low"), (100, SCENARIO_SPEED_HIGH, "100-high"),
    (150, SCENARIO_SPEED_LOW, "150-low"), (150, SCENARIO_SPEED_HIGH, "150-high"),
]

# Health thresholds
#
# DOMINATED_ACTIONS was [2, 3] under every calibration through 2026-07-23
# (both the old 5x5-grid fit and the first 6x6-grid fit before the
# closed-loop density fix), because mu_mig was always small enough that
# tau=15 (or similar large tau) dominated the low end of ACTION_SPACE
# everywhere. RE-RECALIBRATED 2026-07-24 (see config.py's MIG_INTENSITY
# comment: mu_mig is now O(1)/step instead of O(0.1), now that concurrent
# vehicle count actually matches the density label): calibrate_alpha_beta_
# kappa.py's fresh BETA=0.5/KAPPA=0.07 search found tau*={5,3,2} optimal at
# n={50,100,150} -- i.e. tau=2 and tau=3 are now genuinely optimal at high
# density, not dominated at all. The "never optimal" premise this constant
# encoded no longer holds under the current calibration, so it is emptied
# out rather than left silently wrong (an empty DOMINATED_ACTIONS makes the
# dom_pct check below a no-op, which is correct now that no action space
# value is universally dominated).
DOMINATED_ACTIONS = []       # no action is universally dominated under the
                              # 2026-07-24 recalibration -- see note above
DOMINATED_MAX_PCT = 15.0     # kept for backward compatibility with callers;
                              # inert while DOMINATED_ACTIONS is empty
REGRET_MAX_PCT    = 15.0     # per-scenario cap on expected-cost regret vs optimum


# ------------------------------------------------------------------
# Monte-Carlo cost on the EXACT env model (no neural net needed)
# ------------------------------------------------------------------

def mc_cost(density, speed, tau, steps=500, episodes=30, seed=0, risk_lambda=1.0):
    rng = np.random.default_rng(seed)
    import random as _r
    _r.seed(seed)
    mu = mu_mig_model(density, speed)  # [v2]  # recalibrated 2026-07-08
    totals = []
    for _ in range(episodes):
        tot = 0.0
        for _ in range(steps):
            nmig = rng.poisson(mu)
            nfail = sum(0 if compute_migration_cost(speed, tau)[1] else 1
                        for _ in range(nmig))
            tot += compute_joint_cost(tau, nfail, risk_lambda=risk_lambda)
        totals.append(tot / steps)
    return float(np.mean(totals))


def build_mc_table(risk_lambda=1.0):
    """Return {scenario_name: {tau: cost}} and print it.

    risk_lambda (added 2026-07-13): defaults to 1.0, reproducing the
    original unweighted table every DQN/DDQN/static/XGBoost caller already
    relies on -- their behaviour is unchanged. Pass risk_lambda=RISK_LAMBDA
    (or whatever lambda a CR-DDQN run is using) when this table will be used
    to score a CR-DDQN checkpoint's regret, so "optimal"/"regret" reflect
    the SAME cost+risk_lambda*risk objective CR-DDQN's decision policy
    (Q_cost + risk_lambda*Q_risk) actually optimizes. Using the unweighted
    default for that purpose is the checkpoint-selection bug documented in
    memory (project_sdn_vanet_checkpoint_selection_bias) -- it structurally
    penalizes any checkpoint that trades cost for lower failure risk, no
    matter how large risk_lambda is at decision time.
    """
    table = {}
    print(f"\n=== Monte-Carlo mean per-step joint cost by fixed tau "
          f"(exact env model, risk_lambda={risk_lambda:g}) ===")
    header = (f"{'scenario':10} | " +
              " ".join(f"t={t:<2}" for t in ACTION_SPACE) + " | optimal")
    print(header)
    print("-" * len(header))
    for d, s, name in SCENARIOS:
        row = {t: mc_cost(d, s, t, risk_lambda=risk_lambda) for t in ACTION_SPACE}
        table[name] = row
        best = min(row, key=row.get)
        taustar = (ALPHA / (risk_lambda * BETA *
                   mu_mig_model(d, s) *
                   KAPPA)) ** 0.5
        print(f"{name:10} | " + " ".join(f"{row[t]:.3f}" for t in ACTION_SPACE) +
              f" | tau={best} (tau*~{taustar:.1f})")
    return table


# ------------------------------------------------------------------
# Greedy action distribution + regret of a trained policy, per scenario
# ------------------------------------------------------------------

def audit_policy(policy_name, model_file, mc_table):
    import torch
    from models.q_network import QNetwork

    net = QNetwork(STATE_SIZE, ACTION_SIZE)
    net.load_state_dict(torch.load(model_file, map_location="cpu"))
    net.eval()

    print(f"\n=== {policy_name} greedy action distribution "
          f"({os.path.basename(model_file)}) ===")
    print(f"{'scenario':10} | " +
          " ".join(f"t={t:<3}" for t in ACTION_SPACE) +
          " | mode  dom%  exp_cost  opt   regret%")

    # FIX (2026-07-12): reset every MAX_STEPS steps -- see the identical
    # comment in utils/multi_seed.py::regret_per_scenario for the full
    # diagnosis. Without this, the 2000-step rollout drifts past the
    # MAX_STEPS-capped episodes the network was trained on, and the
    # resulting worst-case regret becomes dominated by extrapolation noise
    # (observed swings of 10+ percentage points across identical weights,
    # purely from which RNG seed was active).
    env = SDNVANETEnv()
    worst_regret = 0.0
    worst_dom = 0.0
    for d, s, name in SCENARIOS:
        counts = {a: 0 for a in ACTION_SPACE}
        env.reset()
        env.vehicle_density = d
        env.avg_speed = s
        for i in range(2000):
            if i > 0 and i % MAX_STEPS == 0:
                env.reset()
                env.vehicle_density = d
                env.avg_speed = s
            state = env._get_state()
            with torch.no_grad():
                q = net(torch.FloatTensor(state).unsqueeze(0))
            action = int(torch.argmax(q).item())
            tau = ACTION_SPACE[action]
            counts[tau] += 1
            env.current_interval = tau
            env.step(action)
        total = sum(counts.values())
        mode_tau = max(counts, key=counts.get)
        dom_pct = 100.0 * sum(counts[t] for t in DOMINATED_ACTIONS) / total
        # expected cost of THIS policy in THIS regime, from the MC table
        exp_cost = sum((counts[t] / total) * mc_table[name][t] for t in ACTION_SPACE)
        opt_cost = min(mc_table[name].values())
        regret = 100.0 * (exp_cost - opt_cost) / opt_cost
        worst_regret = max(worst_regret, regret)
        worst_dom = max(worst_dom, dom_pct)
        pct = " ".join(f"{100*counts[t]/total:4.0f}" for t in ACTION_SPACE)
        flag = "" if (dom_pct <= DOMINATED_MAX_PCT and regret <= REGRET_MAX_PCT) else "  <--"
        print(f"{name:10} | {pct} | tau={mode_tau:<3} {dom_pct:4.0f}  "
              f"{exp_cost:.4f}  {opt_cost:.4f}  {regret:5.0f}{flag}")

    problems = []
    if worst_dom > DOMINATED_MAX_PCT:
        problems.append(
            f"aksi terdominasi (tau in {DOMINATED_ACTIONS}) mencapai "
            f"{worst_dom:.0f}% (ambang {DOMINATED_MAX_PCT:.0f}%)"
        )
    if worst_regret > REGRET_MAX_PCT:
        problems.append(
            f"regret terhadap optimum MC mencapai {worst_regret:.0f}% "
            f"(ambang {REGRET_MAX_PCT:.0f}%) -- policy memilih interval yang "
            f"jauh dari optimal di setidaknya satu skenario"
        )

    print(f"\n  VERDIKT {policy_name}: ", end="")
    if problems:
        print("POLICY MASIH TIDAK SEHAT")
        for p in problems:
            print(f"    - {p}")
        print("    => retrain / cek lagi sebelum evaluasi SUMO.")
    else:
        print(f"SEHAT (regret max {worst_regret:.0f}% <= {REGRET_MAX_PCT:.0f}%, "
              f"aksi terdominasi max {worst_dom:.0f}%) -- boleh lanjut ke SUMO.")


def greedy_mean_regret(net, mc_table, steps=300):
    """Mean regret (%) of the greedy policy across the 6 scenarios.

    Used as the model-selection / best-checkpoint criterion during training.
    Unlike raw episodic return (which is dominated by high-density episodes
    because their costs are larger), this weights every traffic regime EQUALLY,
    so a checkpoint is kept only if it is near-optimal across low AND high
    density -- directly fixing the high-density selection bias that caused the
    low-density instability. Lower is better.
    """
    # FIX (2026-07-12): reset every MAX_STEPS steps -- see
    # utils/multi_seed.py::regret_per_scenario for the full diagnosis. This
    # function is called every VAL_EVERY episodes during training to pick
    # the "best" checkpoint, so a state trajectory that drifts past the
    # MAX_STEPS-capped training horizon biases checkpoint selection toward
    # whichever snapshot handled the out-of-distribution tail best, not
    # necessarily the one that is actually best in-distribution.
    import torch
    env = SDNVANETEnv()
    regrets = []
    for d, s, name in SCENARIOS:
        counts = {a: 0 for a in ACTION_SPACE}
        env.reset()
        env.vehicle_density = d
        env.avg_speed = s
        for i in range(steps):
            if i > 0 and i % MAX_STEPS == 0:
                env.reset()
                env.vehicle_density = d
                env.avg_speed = s
            st = env._get_state()
            with torch.no_grad():
                q = net(torch.FloatTensor(st).unsqueeze(0))
            a_idx = int(torch.argmax(q).item())
            counts[ACTION_SPACE[a_idx]] += 1
            env.current_interval = ACTION_SPACE[a_idx]
            env.step(a_idx)
        tot = sum(counts.values())
        exp_cost = sum((counts[t] / tot) * mc_table[name][t] for t in ACTION_SPACE)
        opt_cost = min(mc_table[name].values())
        regrets.append((exp_cost - opt_cost) / opt_cost)
    return float(np.mean(regrets)) * 100.0


def greedy_mean_regret_dual(net, mc_table, risk_lambda, steps=300):
    """Same as greedy_mean_regret(), but for a DualQNetwork (CR-DDQN) that
    returns (q_cost, q_risk) instead of a single Q tensor. The greedy action
    is argmax over the COMBINED policy Q_total = Q_cost + risk_lambda*Q_risk,
    the same policy CRDDQNAgent.select_action() uses at evaluation time, so
    the regret reported here matches what main.py will actually run.

    Used as the model-selection / best-checkpoint criterion during CR-DDQN
    training (train_crddqn.py), directly analogous to greedy_mean_regret()
    for DQN/DDQN.
    """
    # FIX (2026-07-12): reset every MAX_STEPS steps -- see
    # utils/multi_seed.py::regret_per_scenario for the full diagnosis; same
    # rationale as greedy_mean_regret() above, applied to CR-DDQN's
    # checkpoint-selection rollout.
    import torch
    env = SDNVANETEnv()
    regrets = []
    for d, s, name in SCENARIOS:
        counts = {a: 0 for a in ACTION_SPACE}
        env.reset()
        env.vehicle_density = d
        env.avg_speed = s
        for i in range(steps):
            if i > 0 and i % MAX_STEPS == 0:
                env.reset()
                env.vehicle_density = d
                env.avg_speed = s
            st = env._get_state()
            with torch.no_grad():
                q_cost, q_risk = net(torch.FloatTensor(st).unsqueeze(0))
                q_total = q_cost + risk_lambda * q_risk
            a_idx = int(torch.argmax(q_total).item())
            counts[ACTION_SPACE[a_idx]] += 1
            env.current_interval = ACTION_SPACE[a_idx]
            env.step(a_idx)
        tot = sum(counts.values())
        exp_cost = sum((counts[t] / tot) * mc_table[name][t] for t in ACTION_SPACE)
        opt_cost = min(mc_table[name].values())
        regrets.append((exp_cost - opt_cost) / opt_cost)
    return float(np.mean(regrets)) * 100.0


if __name__ == "__main__":
    mc_table = build_mc_table()
    for label, path in [("DQN", "models/dqn_model.pth"),
                        ("DDQN", "models/ddqn_model.pth")]:
        if os.path.exists(path):
            try:
                audit_policy(label, path, mc_table)
            except Exception as e:
                print(f"\n[skip] {label}: {e}")
        else:
            print(f"\n[skip] {label}: {path} not found")