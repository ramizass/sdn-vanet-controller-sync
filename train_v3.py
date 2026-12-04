"""[v3 2026-11-11] Train ONE (agent, seed[, lambda]) job on the v3 environment.

Same agents, networks, hyper-parameters and episode budget as the thesis
(utils/multi_seed.train_one). Only the checkpoint criterion changes, because
the thesis criterion (regret of the *dominant fixed* tau) is meaningless for
a policy that times synchronisations: the kept checkpoint is the one with the
lowest mean regret of its greedy rollout cost against the best fixed
interval, on 6 fixed validation episodes of the training environment
(seeds 7000-7005; cost = sync + lambda * failures, lambda = the agent's
own risk weight, 1.0 for DQN/DDQN). Final scores use 20 separate
validation episodes (seeds 8000-8019).

usage: python3 train_v3.py <dqn|ddqn|crddqn> <seed> [lambda]
"""
import sys, os, csv, json, time, random
import numpy as np
import torch
torch.set_num_threads(1)
from config import (STATE_SIZE, ACTION_SIZE, ACTION_SPACE, EPISODES, MAX_STEPS, TARGET_UPDATE,
                    ALPHA, BETA)
from env.sdn_env import SDNVANETEnv
from agents.dqn_agent import DQNAgent
from agents.ddqn_agent import DDQNAgent
from agents.crddqn_agent import CRDDQNAgent
from models.q_network import QNetwork
from models.dual_q_network import DualQNetwork
from metrics.cost import seed_failures

VAL_EVERY = 50
AGENTS = {"dqn": DQNAgent, "ddqn": DDQNAgent, "crddqn": CRDDQNAgent}


def rollout(policy_fn, seed, lam):
    env = SDNVANETEnv(seed=seed)
    s = env.reset(); tot = 0.0
    for _ in range(MAX_STEPS):
        a = policy_fn(s)
        s, _, done, info = env.step(a)
        tot += info["sync_cost"] + lam * info["fail_cost"]
        if done:
            break
    return tot / MAX_STEPS


def static_table(seeds, lam):
    return {sd: {i: rollout(lambda s, i=i: i, sd, lam) for i in range(ACTION_SIZE)} for sd in seeds}


def greedy_fn(net, dual, lam):
    def f(s):
        with torch.no_grad():
            out = net(torch.as_tensor(s).unsqueeze(0))
            q = out[0] + lam * out[1] if dual else out
        return int(q.argmax(1).item())
    return f


def regret(net, dual, lam, table):
    r = []
    for sd, row in table.items():
        best = min(row.values())
        r.append(100.0 * (rollout(greedy_fn(net, dual, lam), sd, lam) / best - 1.0))
    return float(np.mean(r))


def main():
    aname, seed = sys.argv[1], int(sys.argv[2])
    dual = aname == "crddqn"
    lam = float(sys.argv[3]) if (dual and len(sys.argv) > 3) else 1.0
    tag = f"crddqn_l{lam:g}" if dual else aname
    t0 = time.time()
    val_tab = static_table(range(7000, 7006), lam)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); seed_failures(seed)
    env = SDNVANETEnv(seed=10_000 + seed)
    agent = AGENTS[aname](STATE_SIZE, ACTION_SIZE, risk_lambda=lam) if dual else AGENTS[aname](STATE_SIZE, ACTION_SIZE)
    best, best_state, log, losses = float("inf"), None, [], []
    warm = EPISODES // 6
    for ep in range(EPISODES):
        s = env.reset()
        for _ in range(MAX_STEPS):
            a = agent.select_action(s)
            ns, r, done, info = env.step(a)
            if dual:
                agent.remember(s, a, -info["sync_cost"] / 5.0, -info["fail_cost"] / 5.0, ns, done)
            else:
                agent.remember(s, a, r, ns, done)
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
    final_tab = static_table(range(8000, 8020), lam)
    final = regret(net, dual, lam, final_tab)
    json.dump({"tag": tag, "seed": seed, "lambda": lam, "best_val_regret": best, "final_regret": final,
               "minutes": (time.time() - t0) / 60}, open(f"results/v3_train_{tag}_seed{seed}.json", "w"), indent=1)
    print("FINAL", tag, seed, round(final, 2))


if __name__ == "__main__":
    main()
