"""[exp 2026-12] Train ONE (variant, seed, lambda) job for the revision experiments.

Same training protocol as train_v3.py (environment, episode budget, seeds,
checkpoint selection on validation episodes 7000-7005, final score on
8000-8019); only the agent/reward differs:

  variant     agent                         reward / objective
  --------    ---------------------------   -----------------------------------------
  dqn         agents/dqn_agent.DQNAgent     scalar  -(sync + lam*fail)/5
  ddqn        agents/ddqn_agent.DDQNAgent   scalar  -(sync + lam*fail)/5
  ddqn_per    AblationAgent(dual=0, per=1)  scalar, PER
  ddqn_2h     AblationAgent(dual=1, per=0)  two heads, uniform replay
  crddqn      agents/crddqn_agent           two heads + PER (the proposed method)

With lam = 1 and FAIL_MODEL=linear, dqn/ddqn/crddqn reproduce train_v3.py.
The failure model is taken from the FAIL_MODEL environment variable
(config.p_fail); a non-default model is appended to the tag as __fm-<model>.

usage: python3 train_exp.py <variant> <seed> [lambda]
outputs: models/v3_<tag>_seed<seed>.pth, results/v3_train_<tag>_seed<seed>.json,
         results/v3_<tag>_seed<seed>_convergence.csv
"""
import sys, os, csv, json, time, random
import numpy as np
import torch
torch.set_num_threads(1)
from config import STATE_SIZE, ACTION_SIZE, EPISODES, MAX_STEPS, TARGET_UPDATE, FAIL_MODEL
from env.sdn_env import SDNVANETEnv
from agents.dqn_agent import DQNAgent
from agents.ddqn_agent import DDQNAgent
from agents.crddqn_agent import CRDDQNAgent
from agents.ablation_agent import AblationAgent
from models.q_network import QNetwork
from models.dual_q_network import DualQNetwork
from metrics.cost import seed_failures
from train_v3 import static_table, regret, VAL_EVERY

# EXP_EPISODES overrides the episode budget for smoke tests only (never for real runs).
EPISODES = int(os.environ.get("EXP_EPISODES", EPISODES))

VARIANTS = {          # name: (dual heads?, builder)
    "dqn":      (False, lambda lam: DQNAgent(STATE_SIZE, ACTION_SIZE)),
    "ddqn":     (False, lambda lam: DDQNAgent(STATE_SIZE, ACTION_SIZE)),
    "ddqn_per": (False, lambda lam: AblationAgent(STATE_SIZE, ACTION_SIZE, dual=False, per=True, risk_lambda=lam)),
    "ddqn_2h":  (True,  lambda lam: AblationAgent(STATE_SIZE, ACTION_SIZE, dual=True, per=False, risk_lambda=lam)),
    "crddqn":   (True,  lambda lam: CRDDQNAgent(STATE_SIZE, ACTION_SIZE, risk_lambda=lam)),
}
TWO_CHANNEL = {"ddqn_per", "ddqn_2h", "crddqn"}   # agents whose remember() takes (r_cost, r_risk)


def make_tag(variant, lam, fail_model=FAIL_MODEL):
    dual = VARIANTS[variant][0]
    tag = f"{variant}_l{lam:g}" if (dual or lam != 1.0) else variant
    return tag if fail_model == "linear" else f"{tag}__fm-{fail_model}"


def main():
    variant, seed = sys.argv[1], int(sys.argv[2])
    lam = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    if variant not in VARIANTS:
        sys.exit(f"unknown variant {variant}; choose from {list(VARIANTS)}")
    dual, build = VARIANTS[variant]
    tag = make_tag(variant, lam)
    t0 = time.time()
    print(f"job {tag} seed {seed} (variant={variant}, lambda={lam}, FAIL_MODEL={FAIL_MODEL})", flush=True)

    val_tab = static_table(range(7000, 7006), lam)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); seed_failures(seed)
    env = SDNVANETEnv(seed=10_000 + seed)
    agent = build(lam)
    best, best_state, log, losses = float("inf"), None, [], []
    warm = EPISODES // 6
    for ep in range(EPISODES):
        s = env.reset()
        for _ in range(MAX_STEPS):
            a = agent.select_action(s)
            ns, r, done, info = env.step(a)
            if variant in TWO_CHANNEL:
                agent.remember(s, a, -info["sync_cost"] / 5.0, -info["fail_cost"] / 5.0, ns, done)
            else:
                r_lam = r if lam == 1.0 else -(info["sync_cost"] + lam * info["fail_cost"]) / 5.0
                agent.remember(s, a, r_lam, ns, done)
            agent.train_step()
            l = (getattr(agent, "last_loss_cost", None), getattr(agent, "last_loss_risk", None)) if dual \
                else (getattr(agent, "last_loss", None),)
            if all(x is not None for x in l):
                losses.append(sum(l))
            s = ns
            if done:
                break
        if ep % TARGET_UPDATE == 0:
            agent.update_target_network()
        if ep % VAL_EVERY == 0 or ep == EPISODES - 1:
            reg = regret(agent.q_network, dual, lam, val_tab)
            log.append((ep, float(np.mean(losses)) if losses else float("nan"), reg)); losses = []
            if ep >= warm and reg < best:
                best = reg
                best_state = {k: v.detach().clone() for k, v in agent.q_network.state_dict().items()}
            print(f"ep {ep} regret {reg:.2f}% best {best:.2f}% eps {getattr(agent, 'epsilon', 0):.3f} "
                  f"t={(time.time()-t0)/60:.1f}m", flush=True)

    net = DualQNetwork(STATE_SIZE, ACTION_SIZE) if dual else QNetwork(STATE_SIZE, ACTION_SIZE)
    net.load_state_dict(best_state if best_state is not None else agent.q_network.state_dict()); net.eval()
    os.makedirs("models", exist_ok=True); os.makedirs("results", exist_ok=True)
    torch.save(net.state_dict(), f"models/v3_{tag}_seed{seed}.pth")
    with open(f"results/v3_{tag}_seed{seed}_convergence.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["episode", "recent_avg_loss", "val_regret_pct"]); w.writerows(log)
    final = regret(net, dual, lam, static_table(range(8000, 8020), lam))
    json.dump({"tag": tag, "variant": variant, "seed": seed, "lambda": lam, "fail_model": FAIL_MODEL,
               "dual": dual, "best_val_regret": best, "final_regret": final,
               "minutes": (time.time() - t0) / 60},
              open(f"results/v3_train_{tag}_seed{seed}.json", "w"), indent=1)
    print("FINAL", tag, seed, round(final, 2), flush=True)


if __name__ == "__main__":
    main()
