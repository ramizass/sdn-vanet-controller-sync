"""[v3 2026-11-11] Exact trace replay of the v3 SUMO evaluation.

In the v3 pipeline the SUMO/association dynamics do not depend on the policy
(dedicated mobility RNG), and every policy-dependent quantity (state age,
failures, failure ratio, previous-step cost) is a deterministic function of
the logged per-step trace (vehicles, mean speed, migrations, predictor count)
and of the per-run failure stream FAIL_RNG = random.Random(100000 + run_id),
which main_v3.py consumes once per migration in a fixed order. Replaying a
policy on a trace therefore reproduces main_v3.run_simulation_v3() exactly
(checked against full SUMO runs, see verify in the rerun notes).
"""
import csv
import random
import numpy as np
from env.sdn_env import SDNVANETEnv
from config import *


def load_trace(path):
    rows = list(csv.DictReader(open(path)))
    return dict(n=[int(r['vehicles']) for r in rows], v=[float(r['avg_speed']) for r in rows],
                m=[int(r['n_mig']) for r in rows], pred=[int(r['pred']) for r in rows])


def replay(trace, run_id, policy, lam_eval=1.0, keep_steps=False, fail_model=None):
    rng = random.Random(100000 + run_id)
    last_sync = 0
    mig_events = mig_fail = 0
    last_mig_step = 0
    recent = []
    prev_cost = 0.0
    syncs = 0
    taus = []
    ages_at_mig = []
    steps = []
    J = J_lam = 0.0
    T = len(trace['n'])
    for t in range(T):
        n, v, m, pred = trace['n'][t], trace['v'][t], trace['m'][t], trace['pred'][t]
        age = t - last_sync
        p = p_fail(age, fail_model)   # [exp] linear by default = v3 model
        fails = 0
        for _ in range(m):
            if not (rng.random() > p):
                fails += 1
        if m:
            mig_events += m; mig_fail += fails; last_mig_step = t
            recent.extend([t] * m); ages_at_mig.extend([age] * m)
        recent = [s for s in recent if s >= t - 2 * TAU_PLACEMENT]
        raw = np.array([n, sum(1 for s in recent if s >= t - TAU_PLACEMENT), age, v, pred,
                        mu_mig_model(n, v), mig_events, t - last_mig_step,
                        (mig_fail / mig_events) if mig_events else 0.0, prev_cost], dtype=np.float32)
        tau = int(policy.act(raw, SDNVANETEnv._normalize_state(raw)))
        synced = age >= tau
        if synced:
            last_sync = t; syncs += 1
        cost = ALPHA * synced + BETA * fails
        J += cost; J_lam += ALPHA * synced + lam_eval * BETA * fails
        prev_cost = cost
        taus.append(tau)
        if keep_steps:
            steps.append((t, cost, int(synced), tau, m, fails, age))
    out = dict(J=J / T, J_lam=J_lam / T, sync_rate=syncs / T, sync_term=ALPHA * syncs / T,
               fail_term=BETA * mig_fail / T, M=mig_events, F=mig_fail,
               FR=(mig_fail / mig_events) if mig_events else 0.0,
               mean_age_at_mig=float(np.mean(ages_at_mig)) if ages_at_mig else 0.0,
               tau_mean=float(np.mean(taus)))
    if keep_steps:
        out['steps'] = steps
    return out
