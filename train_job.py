"""[v2 2026-11-11] Train ONE (agent, seed) job with the thesis' own
utils/multi_seed.train_one() protocol (same episodes, checkpoint selection
by balanced MC regret after warm-up), so jobs can run in parallel.
usage: python3 train_job.py <dqn|ddqn|crddqn> <seed>
"""
import sys, os, json, time
import torch
torch.set_num_threads(1)
from config import RISK_LAMBDA
from utils.multi_seed import AGENTS, DUAL_HEAD_AGENTS, train_one, regret_per_scenario, set_seed
from utils.policy_audit import build_mc_table
from metrics.cost import seed_failures

aname, seed = sys.argv[1], int(sys.argv[2])
is_dual = aname in DUAL_HEAD_AGENTS
lam = RISK_LAMBDA if is_dual else 1.0
tag = f"{aname}_l{lam:g}" if is_dual else aname
t0 = time.time()
set_seed(1000 + seed); seed_failures(1000 + seed)
mc_table = build_mc_table(risk_lambda=lam)
seed_failures(seed)
net = train_one(AGENTS[aname], seed, mc_table, is_dual=is_dual, risk_lambda=lam, tag=tag)
os.makedirs("models", exist_ok=True)
torch.save(net.state_dict(), f"models/{tag}_seed{seed}.pth")
set_seed(2000 + seed); seed_failures(2000 + seed)
regrets, doms, dominant = regret_per_scenario(net, mc_table, is_dual=is_dual, risk_lambda=lam)
out = {"tag": tag, "seed": seed, "risk_lambda": lam, "regret_pct": regrets,
       "dominant_tau": dominant, "worst_regret": max(regrets.values()),
       "minutes": (time.time() - t0) / 60, "mc_table": mc_table}
json.dump(out, open(f"results/train_{tag}_seed{seed}.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("tag", "seed", "worst_regret", "minutes")}))
