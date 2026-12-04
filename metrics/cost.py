# metrics/cost.py

import random
from config import *

# [v2 2026-11-11] Dedicated RNG for migration-failure draws so that they do
# not interleave with the mobility stream. In evaluation it is seeded per
# run_id, so the k-th migration of a run uses the same uniform draw under
# every policy (common random numbers for paired comparison).
FAIL_RNG = random.Random()

def seed_failures(seed):
    FAIL_RNG.seed(seed)


def compute_joint_cost(tau, n_fail, risk_lambda=1.0):
    """
    Thesis joint cost formula: C_total(t) = alpha/tau(t) + risk_lambda * beta * n_fail(t)

    This is the primary evaluation metric and the quantity the RL agent
    minimises via reward = -C_total / 5.

    risk_lambda defaults to 1.0, which reproduces the original scalar cost
    DQN/DDQN/static/XGBoost are all evaluated against (apples-to-apples,
    unchanged behaviour for every existing caller). Pass risk_lambda=
    config.RISK_LAMBDA (or whatever lambda a given CR-DDQN checkpoint was
    trained/selected at) when this function is used to score THAT
    checkpoint's regret -- see utils/policy_audit.py::build_mc_table() and
    the 2026-07-13 checkpoint-selection-bias fix in train_crddqn.py, which
    is the reason this parameter exists: CR-DDQN's decision policy already
    combines Q_cost + risk_lambda*Q_risk, so scoring its checkpoints against
    an unweighted (lambda=1) cost table structurally favours whichever
    checkpoint behaves like a lambda=1 (cost-only) policy, regardless of
    what risk_lambda CR-DDQN was actually trained at.

    Parameters
    ----------
    tau         : int   -- active synchronization interval (steps)
    n_fail      : int   -- migration failure events at this decision step
    risk_lambda : float -- weight on the failure term (default 1.0 = the
                  original unweighted formula every other agent is scored
                  against)

    Returns
    -------
    float -- joint operational cost for this step
    """
    return ALPHA / tau + risk_lambda * BETA * n_fail


def compute_sync_cost(vehicle_count):
    """
    Detailed synchronization delay model for logging purposes.

    Computes total sync delay from transmission delay (RTT), propagation
    delay, and processing delay, scaled by a congestion factor.
    Result is used for per-scenario metric breakdown in results CSVs;
    it is NOT used for the reward signal (which uses compute_joint_cost).

    Parameters
    ----------
    vehicle_count : int -- number of active vehicles (proxy for state size)
    """
    tx_delay          = (vehicle_count * NETWORK_STATE_BYTES) / BANDWIDTH
    prop_delay        = DISTANCE / PROP_SPEED
    proc_delay        = vehicle_count * T_UPDATE
    congestion_factor = 1 + (vehicle_count / 50)
    sync_delay        = (tx_delay * 2) + prop_delay + (proc_delay * 5)
    sync_cost         = sync_delay * SYNC_WEIGHT * congestion_factor
    return sync_cost, sync_delay


def compute_migration_cost(avg_speed, staleness):
    """
    Detailed per-migration cost model for logging purposes.

    Migration failure probability follows the linear model:
        fail_prob(tau) = P0 + KAPPA * tau
    where tau (staleness) is the current sync interval. A longer interval
    leaves the destination controller state more stale, increasing the
    probability that flow-rule installation fails and re-migration is needed.

    Result is used for detailed logging only; the reward uses compute_joint_cost,
    which counts failures (n_fail) rather than computing their continuous cost.

    Parameters
    ----------
    avg_speed : float -- vehicle speed (m/s), scales delay cost
    staleness : int   -- current sync interval (determines fail_prob)
    """
    speed_factor = avg_speed / 10
    fail_prob    = min(1.0, P0 + KAPPA * staleness)
    success      = (FAIL_RNG.random() > fail_prob)

    if success:
        delay = FAIL_RNG.uniform(0.05, 0.2)
        cost  = delay
    else:
        delay = FAIL_RNG.uniform(0.5, 1.5)
        cost  = LAMBDA_PENALTY * delay

    cost *= speed_factor
    return cost, success