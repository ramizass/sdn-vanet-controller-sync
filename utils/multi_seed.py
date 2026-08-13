# utils/multi_seed.py
#
# Train each agent (DQN, DDQN, CR-DDQN) across multiple random seeds, audit
# every seed against the Monte-Carlo optimum, and report mean +/- std regret
# per scenario.
#
# WHY: single-run results in this stochastic environment are unreliable (the
# greedy policy can flip between healthy and collapsed across seeds). Reporting
# mean +/- std over several seeds is what makes the DQN-vs-DDQN-vs-CR-DDQN
# comparison defensible for the thesis. CR-DDQN was originally trained with a
# single unseeded run (train_crddqn.py) while DQN/DDQN already went through
# this multi-seed protocol -- that asymmetry is fixed here so all three agents
# are selected by the SAME procedure (same EPISODES, same seed count, same
# regret-based best-seed criterion), not just the same hyperparameters.
#
# No SUMO/Mininet needed (uses the synthetic SDNVANETEnv). Needs torch.
#
# Usage (from project root):
#   python3 -m utils.multi_seed                          # 5 seeds, dqn+ddqn
#   python3 -m utils.multi_seed --seeds 10 --agents dqn,ddqn,crddqn
#   python3 -m utils.multi_seed --seeds 10 --agents crddqn
#
#   # RISK_LAMBDA sweep (crddqn only): trains one full 10-seed batch PER
#   # lambda value, so the cost-vs-failure trade-off curve
#   # (utils/lambda_sweep_plot.py) is built from best-of-N-seed checkpoints,
#   # not single noisy runs -- consistent with how dqn/ddqn/crddqn(lambda=1)
#   # were already selected.
#   python3 -m utils.multi_seed --seeds 10 --agents crddqn \
#       --risk-lambdas 0.5,1.0,1.5,2.0,3.0
#
# Outputs:
#   models/<tag>_seed<k>.pth          best-validation model per seed
#     (tag = agent name for dqn/ddqn; "crddqn_l<lambda>" per swept lambda)
#   results/multiseed_regret.csv      per-seed and mean+/-std regret table

import os
import sys
import csv
import argparse
import random

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    STATE_SIZE, ACTION_SIZE, ACTION_SPACE,
    EPISODES, MAX_STEPS, TARGET_UPDATE, ALPHA, BETA, RISK_LAMBDA,
)
from env.sdn_env import SDNVANETEnv
from agents.dqn_agent import DQNAgent
from agents.ddqn_agent import DDQNAgent
from agents.crddqn_agent import CRDDQNAgent
from models.q_network import QNetwork
from models.dual_q_network import DualQNetwork
from utils.policy_audit import (
    build_mc_table, greedy_mean_regret, greedy_mean_regret_dual,
    SCENARIOS, DOMINATED_ACTIONS, REGRET_MAX_PCT, DOMINATED_MAX_PCT,
)

VAL_EVERY = 50
VAL_EPISODES = 30
AGENTS = {"dqn": DQNAgent, "ddqn": DDQNAgent, "crddqn": CRDDQNAgent}
DUAL_HEAD_AGENTS = {"crddqn"}   # agents using DualQNetwork (q_cost, q_risk)

# =========================================================
# DIVERSITY FLOOR -- PRAGMATIC PROTOCOL FIX (2026-07-09)
# =========================================================
# Finding (utils/seed_action_diagnostic.py, run against the 5 already-trained
# seeds per agent): worst-case-regret-only selection systematically prefers a
# seed that picks ONE constant action across all 6 scenarios (because a
# constant "safe" action can already be close to optimal everywhere under
# this thesis's cost calibration -- see config.py's BETA/KAPPA recalibration
# note) over a seed that genuinely differentiates its action by
# density but is slightly noisier (higher regret). Concretely: for dqn,
# seed2 (constant tau=10, worst regret 0.7%) was selected over seed0 (tau=15
# at density 50 -> tau=10 at density>=100, matching the true MC-optimal
# switching point, worst regret 10.4%).
#
# DIVERSITY_MIN is a JUDGMENT CALL for this thesis, not derived from any RL
# checkpoint-selection literature -- it only requires that the selected seed
# respond differently to at least 2 distinct density regimes (out of 6
# scenarios) before its regret is even considered. This does not favour any
# specific agent (dqn/ddqn/crddqn are all screened by the same rule) and
# does not touch reward/BETA/KAPPA/RISK_LAMBDA, so it is not result-driven
# tuning -- it only changes which of the ALREADY-TRAINED seeds counts as
# "best".
#
# NO LONGER USED AS A GATE (2026-07-12): once the periodic-reset evaluation
# fix landed (regret_per_scenario below), every already-trained checkpoint
# re-audited SEHAT (worst regret 0.5%-9.8%), yet almost all of them still
# have diversity=1/6. The exact Monte-Carlo table this script prints
# (build_mc_table()) explains why: cost(tau=10) == cost(tau=15) for the
# 50-* scenarios, and tau=10 is separately optimal for 100-*/150-*, so a
# near-constant tau~10 policy is close to the TRUE joint optimum across all
# 6 scenarios at once -- diversity>=2 was rejecting seeds with excellent
# regret in favour of no seed at all (every job fell back to the
# regret-only rule anyway). DIVERSITY_MIN is kept as a constant purely so
# diversity is still computed and reported for transparency; see the
# best-seed selection block below for the actual (now regret-only) rule.
DIVERSITY_MIN = 2


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def evaluate(agent, env, episodes=VAL_EPISODES):
    saved = agent.epsilon
    agent.epsilon = 0.0
    returns = []
    for _ in range(episodes):
        s = env.reset()
        tot = 0.0
        for _ in range(MAX_STEPS):
            a = agent.select_action(s)
            s, r, done, _ = env.step(a)
            tot += r
            if done:
                break
        returns.append(tot)
    agent.epsilon = saved
    return float(np.mean(returns))


def train_one(AgentClass, seed, mc_table, is_dual=False, risk_lambda=RISK_LAMBDA,
              tag=None):
    """Train one agent from scratch; return the best-checkpoint net.

    Best checkpoint = LOWEST balanced mean regret across the 6 scenarios
    (greedy_mean_regret / greedy_mean_regret_dual), not raw episodic return.
    Raw return is dominated by high-density episodes (their costs are
    larger), which biased selection toward high-density competence and left
    low-density behaviour unstable. Identical criterion and episode budget
    for every agent -- only the reward channel(s), audit function, and
    risk_lambda (dual-head CR-DDQN only) differ.

    CONVERGENCE LOGGING (2026-07-09): previously neither this function nor
    train_dqn.py/train_ddqn.py ever surfaced the training LOSS -- only
    reward and regret. train_dqn.py/train_ddqn.py even declare a
    `loss_history = []` that is never appended to (dead code). This meant
    "is training actually converged by episode 3000, or still noisy?" was
    never answerable from data, only guessed at from the reward curve. Each
    agent now exposes `last_loss` (single-head) or `last_loss_cost` /
    `last_loss_risk` (CR-DDQN's dual head) after every train_step() call;
    this function averages that over each VAL_EVERY-episode window and
    writes it to results/<tag>_seed<seed>_convergence.csv (episode,
    recent_avg_loss, regret_pct) purely for inspection -- it does not feed
    back into training, best-checkpoint selection, or any reward/config
    value, so this is observational only, not a training change.
    """
    set_seed(seed)
    env = SDNVANETEnv()
    agent = AgentClass(STATE_SIZE, ACTION_SIZE) if not is_dual else \
        AgentClass(STATE_SIZE, ACTION_SIZE, risk_lambda=risk_lambda)

    best_regret = float("inf")
    best_state = None
    recent_losses = []
    convergence_log = []  # (episode, recent_avg_loss, regret_pct)

    # WARMUP_EPISODES (2026-07-12, pragmatic protocol fix, not literature-derived):
    # checkpoint selection below skips ep < WARMUP_EPISODES entirely. Root cause:
    # at ep=0 (and other very early checkpoints) the network is still close to its
    # random initialization, having taken only ~1 episode of gradient steps. In
    # this cost landscape a near-constant tau~10 policy is close to the true MC
    # joint-optimum (see utils/policy_audit.py::build_mc_table), so an untrained
    # network can score a deceptively LOW regret purely because its random init
    # happens to argmax to a decent action -- not because it learned anything.
    # Confirmed directly from results/dqn_seed2_convergence.csv and
    # results/ddqn_seed2_convergence.csv: episode 0's regret (0.38%) was LOWER
    # than every one of the ~59 later checkpoints in both logs, so `best_state`
    # locked onto the (seed-identical) near-init network for both jobs, and the
    # two saved seed2 checkpoints ended up bitwise IDENTICAL despite the two
    # agents' training genuinely diverging afterward (verified via
    # check_weights_identical.py: file hashes differ but every weight tensor is
    # byte-identical). WARMUP_EPISODES was a judgment call of roughly 1/6 of
    # EPISODES, well before the epsilon floor per config, not a value derived
    # from any checkpoint-selection literature -- it exists purely to stop an
    # under-trained checkpoint from ever being eligible as "best".
    #
    # FIX (2026-07-28): this was hardcoded to 500, correct only for the old
    # EPISODES=3000 (500/3000 = 1/6). After the migration_count-saturation
    # fix reduced EPISODES to 600 (config.py, same date) to hold the total
    # env-step budget constant under 5x-longer episodes, a hardcoded 500
    # would silently invert the ratio -- warmup would eat 500/600 = 83% of
    # training instead of ~17%, leaving only the last ~100 episodes eligible
    # for best-checkpoint selection instead of the intended ~2500. Expressing
    # this as a fraction of EPISODES keeps the ~1/6 ratio intact regardless of
    # how EPISODES is configured.
    WARMUP_EPISODES = EPISODES // 6

    for ep in range(EPISODES):
        s = env.reset()
        for _ in range(MAX_STEPS):
            a = agent.select_action(s)
            ns, r, done, info = env.step(a)

            if is_dual:
                # Same additive decomposition used by train_crddqn.py:
                # reward_cost + reward_risk == the scalar reward DQN/DDQN
                # train on, by construction.
                reward_cost = -(ALPHA / info["sync_interval"]) / 5.0
                reward_risk = -(BETA * info["failures_this_step"]) / 5.0
                agent.remember(s, a, reward_cost, reward_risk, ns, done)
            else:
                agent.remember(s, a, r, ns, done)

            agent.train_step()

            if is_dual:
                lc = getattr(agent, "last_loss_cost", None)
                lr_ = getattr(agent, "last_loss_risk", None)
                if lc is not None and lr_ is not None:
                    recent_losses.append(lc + lr_)
            else:
                l = getattr(agent, "last_loss", None)
                if l is not None:
                    recent_losses.append(l)

            s = ns
            if done:
                break
        if ep % TARGET_UPDATE == 0:
            agent.update_target_network()
        if ep % VAL_EVERY == 0:
            if is_dual:
                reg = greedy_mean_regret_dual(agent.q_network, mc_table, agent.risk_lambda)
            else:
                reg = greedy_mean_regret(agent.q_network, mc_table)
            avg_loss = float(np.mean(recent_losses)) if recent_losses else float("nan")
            convergence_log.append((ep, avg_loss, reg))
            recent_losses = []
            if ep >= WARMUP_EPISODES and reg < best_regret:
                best_regret = reg
                best_state = {k: v.detach().clone()
                              for k, v in agent.q_network.state_dict().items()}

    if tag is not None:
        os.makedirs("results", exist_ok=True)
        conv_path = f"results/{tag}_seed{seed}_convergence.csv"
        with open(conv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episode", "recent_avg_loss", "regret_pct"])
            w.writerows(convergence_log)

    if is_dual:
        net = DualQNetwork(STATE_SIZE, ACTION_SIZE)
    else:
        net = QNetwork(STATE_SIZE, ACTION_SIZE)
    net.load_state_dict(best_state if best_state is not None
                        else agent.q_network.state_dict())
    net.eval()
    return net


def regret_per_scenario(net, mc_table, is_dual=False, risk_lambda=RISK_LAMBDA):
    """Greedy regret (%) vs the MC optimum, per scenario.

    is_dual=True handles a DualQNetwork (CR-DDQN), combining its two heads
    into the same Q_total = Q_cost + risk_lambda*Q_risk policy used at
    decision time (agents/crddqn_agent.py), instead of a single Q tensor.

    Returns (regrets, doms, dominant): `dominant[name]` is the most-picked
    tau in that scenario -- added (2026-07-09) so callers can compute a
    diversity score (# of distinct dominant actions across scenarios)
    without a second rollout. See DIVERSITY_MIN above.

    FIX (2026-07-12): the 2000-step rollout per scenario previously ran
    continuously from a single env.reset(), but the agent was only ever
    TRAINED on episodes capped at MAX_STEPS (100) steps. Past step 100 the
    state features (migration_count, time_since_migration, etc.) drift into
    a region the network never saw during training, so its greedy choices
    there are close to extrapolation noise rather than a trained decision.
    Empirically this made the reported worst-case regret swing by 10+
    percentage points across identical weights depending purely on which
    RNG seed happened to be active (verified: same crddqn_seed0 weights
    gave worst-case regret anywhere from 18.7% to 56.9% across 8 otherwise
    identical runs) -- enough to flip the SEHAT/TIDAK SEHAT verdict on pure
    luck. Resetting every MAX_STEPS steps keeps every evaluated state
    in-distribution with training and made the same model's worst-case
    regret reproduce to within 0.0 percentage points across 6 reruns.
    """
    env = SDNVANETEnv()
    regrets = {}
    doms = {}
    dominant = {}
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
            st = env._get_state()
            with torch.no_grad():
                if is_dual:
                    q_cost, q_risk = net(torch.FloatTensor(st).unsqueeze(0))
                    q = q_cost + risk_lambda * q_risk
                else:
                    q = net(torch.FloatTensor(st).unsqueeze(0))
            a_idx = int(torch.argmax(q).item())
            tau = ACTION_SPACE[a_idx]
            counts[tau] += 1
            env.current_interval = tau
            env.step(a_idx)
        tot = sum(counts.values())
        exp_cost = sum((counts[t] / tot) * mc_table[name][t] for t in ACTION_SPACE)
        opt_cost = min(mc_table[name].values())
        regrets[name] = 100.0 * (exp_cost - opt_cost) / opt_cost
        doms[name] = 100.0 * sum(counts[t] for t in DOMINATED_ACTIONS) / tot
        dominant[name] = max(counts, key=counts.get)
    return regrets, doms, dominant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--agents", type=str, default="dqn,ddqn")
    ap.add_argument("--risk-lambdas", type=str, default=None,
                     help="Comma-separated RISK_LAMBDA values to sweep for "
                          "crddqn (e.g. 0.5,1.0,1.5,2.0,3.0). Each value gets "
                          "its own full --seeds batch, tagged "
                          "'crddqn_l<lambda>'. Ignored for dqn/ddqn.")
    args = ap.parse_args()
    agent_names = [a.strip() for a in args.agents.split(",") if a.strip() in AGENTS]

    # Build the job list: (tag, AgentClass, is_dual, risk_lambda).
    # tag is what gets used for model filenames / CSV rows / print labels.
    # Non-crddqn agents get exactly one job (tag == aname). crddqn gets one
    # job per swept lambda if --risk-lambdas was given, else a single job at
    # config.RISK_LAMBDA (the apples-to-apples-with-DDQN default).
    jobs = []
    for aname in agent_names:
        AgentClass = AGENTS[aname]
        is_dual = aname in DUAL_HEAD_AGENTS
        if is_dual and args.risk_lambdas:
            lambdas = [float(x.strip()) for x in args.risk_lambdas.split(",") if x.strip()]
            for lam in lambdas:
                tag = f"{aname}_l{lam:g}"
                jobs.append((tag, AgentClass, is_dual, lam))
        else:
            lam = RISK_LAMBDA if is_dual else None
            jobs.append((aname, AgentClass, is_dual, lam))

    tags = [j[0] for j in jobs]

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    print(f"Multi-seed sweep: jobs={tags} seeds={args.seeds} "
          f"episodes={EPISODES}\n")

    # Unweighted (lambda=1) table: used for dqn/ddqn jobs, unchanged from
    # before, and printed once as the reference table.
    mc_table = build_mc_table()
    scen_names = [n for _, _, n in SCENARIOS]

    # FIX (2026-07-13): dual-head (CR-DDQN) jobs must be trained/selected
    # against a MC table weighted by THAT job's own risk_lambda, not the
    # unweighted table above -- otherwise checkpoint selection always
    # rewards whichever snapshot behaves closest to the lambda=1 cost-optimal
    # tau, regardless of what risk_lambda the job is actually sweeping over.
    # This is the same bug fixed in train_crddqn.py; see
    # memory/project_sdn_vanet_checkpoint_selection_bias.md. One table is
    # built per DISTINCT risk_lambda among the jobs (cached) rather than per
    # job, since --risk-lambdas can repeat a value across multiple tags.
    dual_lambdas = sorted({
        risk_lambda if risk_lambda is not None else RISK_LAMBDA
        for _, _, is_dual, risk_lambda in jobs if is_dual
    })
    mc_table_by_lambda = {}
    for lam in dual_lambdas:
        if lam == 1.0:
            mc_table_by_lambda[lam] = mc_table  # reuse, no need to rebuild
        else:
            print(f"\n[building weighted MC table for risk_lambda={lam:g}]")
            mc_table_by_lambda[lam] = build_mc_table(risk_lambda=lam)

    # collected[tag][scenario] = list of regrets across seeds
    collected = {t: {n: [] for n in scen_names} for t in tags}
    # collected_dominant[tag][seed] = {scenario: dominant_tau} -- used to
    # compute the diversity floor below (DIVERSITY_MIN).
    collected_dominant = {t: {} for t in tags}
    rows = []

    for tag, AgentClass, is_dual, risk_lambda in jobs:
        lam = risk_lambda if risk_lambda is not None else RISK_LAMBDA
        job_mc_table = mc_table_by_lambda[lam] if is_dual else mc_table
        for seed in range(args.seeds):
            print(f"[{tag}] training seed {seed} ...", flush=True)
            net = train_one(AgentClass, seed, job_mc_table, is_dual=is_dual,
                            risk_lambda=lam, tag=tag)
            torch.save(net.state_dict(), f"models/{tag}_seed{seed}.pth")
            regrets, doms, dominant = regret_per_scenario(
                net, job_mc_table, is_dual=is_dual, risk_lambda=lam)
            for n in scen_names:
                collected[tag][n].append(regrets[n])
            collected_dominant[tag][seed] = dominant
            diversity = len(set(dominant.values()))
            worst = max(regrets.values())
            verdict = ("SEHAT" if worst <= REGRET_MAX_PCT and
                       max(doms.values()) <= DOMINATED_MAX_PCT else "TIDAK SEHAT")
            print("    regret%: " +
                  "  ".join(f"{n}={regrets[n]:.0f}" for n in scen_names) +
                  f"  | worst={worst:.0f} | diversity={diversity}/6 -> {verdict}")
            rows.append([tag, seed] + [f"{regrets[n]:.1f}" for n in scen_names]
                        + [f"{worst:.1f}", str(diversity), verdict])

    # ---- summary mean+/-std AND median+IQR ----
    # Median + IQR is the primary metric: heavy-tailed distributions (rare
    # catastrophic-failure seeds) inflate the mean without changing the
    # typical behaviour. Median is robust to those outliers; IQR (Q75-Q25)
    # captures spread without being dominated by a single bad seed.
    # Mean+/-std is retained for completeness and cross-paper comparability.

    print("\n=== MEAN +/- STD regret (%) over seeds ===")
    head = f"{'job':14} | " + " ".join(f"{n:>9}" for n in scen_names) + " |   mean"
    print(head)
    print("-" * len(head))
    summary_mean_rows = []
    summary_median_rows = []
    best_seed_info = {}   # tag -> (seed_idx, worst_regret, diversity, note)

    for tag in tags:
        vals = collected[tag]            # dict: scenario -> [regret per seed]
        means = {n: np.mean(vals[n]) for n in scen_names}
        stds  = {n: np.std(vals[n], ddof=1) if args.seeds > 1 else 0.0
                 for n in scen_names}
        overall_mean = np.mean([means[n] for n in scen_names])
        cells = " ".join(f"{means[n]:4.0f}±{stds[n]:<4.0f}" for n in scen_names)
        print(f"{tag:14} | {cells} | {overall_mean:6.1f}")
        summary_mean_rows.append([tag] +
                                  [f"{means[n]:.1f}±{stds[n]:.1f}" for n in scen_names]
                                  + [f"{overall_mean:.1f}"])

        medians = {n: float(np.median(vals[n])) for n in scen_names}
        q25     = {n: float(np.percentile(vals[n], 25)) for n in scen_names}
        q75     = {n: float(np.percentile(vals[n], 75)) for n in scen_names}
        iqrs    = {n: q75[n] - q25[n] for n in scen_names}
        overall_median = np.mean([medians[n] for n in scen_names])
        summary_median_rows.append([tag] +
                                    [f"{medians[n]:.1f}±{iqrs[n]:.1f}" for n in scen_names]
                                    + [f"{overall_median:.1f}"])

        # Best seed = lowest worst-case regret across all scenarios, subject
        # to the REGRET_MAX_PCT ceiling (see utils/policy_audit.py's "SEHAT"
        # threshold, =15%). Originally (2026-07-09) this was ALSO gated on
        # DIVERSITY_MIN -- a seed had to respond differently to at least 2
        # density regimes before being eligible -- to stop a seed that just
        # picks one constant "safe" action from being preferred over a
        # genuinely density-adaptive one.
        #
        # DROPPED (2026-07-12): the diversity floor is not just unmet in
        # practice, it is close to UNSATISFIABLE for this thesis's current
        # cost calibration. The exact Monte-Carlo table (build_mc_table(),
        # printed above) shows cost(tau=10) == cost(tau=15) for the 50-*
        # scenarios and tau=10 is separately optimal for 100-*/150-*, so a
        # near-constant tau~10 policy is not a training failure to route
        # around -- it is close to the actual joint optimum across all 6
        # scenarios simultaneously. Requiring diversity>=2 on top of that
        # was rejecting seeds with excellent (near-0%) regret in favour of
        # a same-or-worse-regret seed that only "looked" adaptive, or (once
        # the 2026-07-12 evaluation periodic-reset fix landed) falling back
        # to the regret-only rule anyway on almost every job. Diversity is
        # still computed and reported below for transparency -- e.g. to
        # flag if a genuinely low-regret seed is ALSO low-diversity, which
        # is expected here and should be explained via the MC table in the
        # thesis narrative, not treated as a defect -- it just no longer
        # blocks a seed from being selected as "best".
        n_seeds = args.seeds
        worst_per_seed = [max(vals[n][s] for n in scen_names) for s in range(n_seeds)]
        diversity_per_seed = [
            len(set(collected_dominant[tag][s].values())) for s in range(n_seeds)
        ]
        candidates = [s for s in range(n_seeds) if worst_per_seed[s] <= REGRET_MAX_PCT]
        if candidates:
            best_s = min(candidates, key=lambda s: worst_per_seed[s])
            diversity_note = (f"diversity={diversity_per_seed[best_s]}/6, "
                               f"worst regret {worst_per_seed[best_s]:.1f}% <= "
                               f"{REGRET_MAX_PCT:.0f}% ceiling "
                               f"({len(candidates)}/{n_seeds} seeds SEHAT)")
        else:
            # No seed clears the regret ceiling at all -- fall back to the
            # lowest worst-case regret, printed plainly as a real finding
            # (this job has no SEHAT seed) rather than silently picking one.
            best_s = int(np.argmin(worst_per_seed))
            diversity_note = (f"WARNING: no seed reached worst regret<="
                               f"{REGRET_MAX_PCT:.0f}% (best available: "
                               f"{worst_per_seed[best_s]:.1f}%) -- fell back to "
                               f"lowest worst-case regret only")
        best_seed_info[tag] = (best_s, worst_per_seed[best_s],
                                diversity_per_seed[best_s], diversity_note)

    print("\n=== MEDIAN +/- IQR regret (%) over seeds  [primary metric] ===")
    print(head)
    print("-" * len(head))
    for tag, row in zip(tags, summary_median_rows):
        scenario_cells = " ".join(
            f"{row[i+1].split('±')[0]:>4}±{row[i+1].split('±')[1]:<4}"
            for i in range(len(scen_names))
        )
        print(f"{tag:14} | {scenario_cells} | {row[-1]:>6}")

    # ---- best-seed report (for copying to main.py / main_lambda_sweep.py) ----
    print(f"\n=== BEST SEED per job (regret-only selection, diversity reported "
          f"not gated -- see 2026-07-12 note near DIVERSITY_MIN) ===")
    for tag, (best_s, worst_r, diversity, note) in best_seed_info.items():
        src = f"models/{tag}_seed{best_s}.pth"
        dst = f"models/{tag}_model.pth"
        print(f"  {tag}: seed {best_s}  (worst regret {worst_r:.1f}%, {note})")
        print(f"    cp {src} {dst}")

    # ---- save CSV ----
    csv_path = "results/multiseed_regret.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["job", "seed"] + scen_names + ["worst", "diversity", "verdict"])
        w.writerows(rows)
        w.writerow([])
        w.writerow(["job (mean+/-std)"] + scen_names + ["overall_mean"])
        w.writerows(summary_mean_rows)
        w.writerow([])
        w.writerow(["job (median+/-IQR)"] + scen_names + ["overall_median"])
        w.writerows(summary_median_rows)
        w.writerow([])
        w.writerow(["best_seed", "job", "seed", "worst_regret", "diversity",
                    "note", "src_model", "dst_model"])
        for tag, (best_s, worst_r, diversity, note) in best_seed_info.items():
            w.writerow(["best_seed", tag, best_s, f"{worst_r:.1f}", f"{diversity}/6",
                        note, f"models/{tag}_seed{best_s}.pth",
                        f"models/{tag}_model.pth"])
    print(f"\nSaved per-seed models to models/<job>_seed<k>.pth")
    print(f"Saved regret table to {csv_path}")


if __name__ == "__main__":
    main()