"""[exp 2026-12] Per-decision inference latency of the trained policies (review R63).

Times one greedy decision (state normalisation excluded) with batch size 1 on
one CPU thread: 1,000 warm-up calls, then 20,000 timed calls per network.
usage: python3 latency_exp.py   -> results/exp_latency.json
"""
import json, platform, time
import numpy as np
import torch
torch.set_num_threads(1)
from config import STATE_SIZE, ACTION_SIZE
from models.q_network import QNetwork
from models.dual_q_network import DualQNetwork


def bench(net, dual, lam=1.0, n=20000):
    x = torch.rand(1, STATE_SIZE)
    def act():
        with torch.no_grad():
            out = net(x)
            q = out[0] + lam * out[1] if dual else out
            return int(q.argmax(1).item())
    for _ in range(1000):
        act()
    t = np.empty(n)
    for i in range(n):
        t0 = time.perf_counter(); act(); t[i] = time.perf_counter() - t0
    return {k: float(np.percentile(t, p) * 1e6) for k, p in (("p50_us", 50), ("p95_us", 95), ("p99_us", 99))}


res = {"cpu": platform.processor() or platform.machine(), "torch": torch.__version__,
       "params": {}, "latency": {}}
for name, dual, cls, path in (("DDQN (single head)", False, QNetwork, "models/v3_ddqn_seed0.pth"),
                              ("CR-DDQN (two heads)", True, DualQNetwork, "models/v3_crddqn_l1_seed0.pth")):
    net = cls(STATE_SIZE, ACTION_SIZE); net.load_state_dict(torch.load(path, map_location="cpu")); net.eval()
    res["params"][name] = sum(p.numel() for p in net.parameters())
    res["latency"][name] = bench(net, dual)
json.dump(res, open("results/exp_latency.json", "w"), indent=1)
print(json.dumps(res, indent=1))
