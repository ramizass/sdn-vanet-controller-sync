# utils/audit_saved_seeds.py
#
# Re-audit ALREADY-TRAINED per-seed checkpoints (models/<tag>_seed<k>.pth)
# against the Monte-Carlo optimum and pick the best seed, WITHOUT retraining.
#
# WHY THIS EXISTS: utils/multi_seed.py writes its regret table to a single
# fixed path, results/multiseed_regret.csv, opened in "w" (overwrite) mode.
# Running `python3 -m utils.multi_seed --agents dqn,ddqn` and then, in a
# separate invocation, `--agents crddqn --risk-lambdas ...` trains BOTH
# correctly (models/dqn_seed*.pth etc. all exist), but the second run's CSV
# write clobbers the first run's regret/best-seed rows -- the DQN model
# files survive, the DQN regret numbers used to pick a "best" seed do not.
# Retraining DQN from scratch just to regenerate that table is wasteful
# (2026-08-07/08 post-defense revision, 5-day deadline) when the checkpoints
# themselves are already on disk. This script re-runs ONLY the audit step
# (regret_per_scenario from utils/multi_seed.py) against those existing
# checkpoints, at the SAME criterion multi_seed.py uses for "best seed"
# (lowest worst-case regret, subject to the REGRET_MAX_PCT=15% ceiling),
# so the selected model is consistent with how every other seed-selected
# checkpoint in this project was chosen.
#
# Usage (from project root, needs torch, no SUMO/Mininet):
#   python3 -m utils.audit_saved_seeds --tag dqn --seeds 0,1,2 --agent dqn
#   python3 -m utils.audit_saved_seeds --tag crddqn_l1 --seeds 0,1,2 \
#       --agent crddqn --risk-lambda 1.0
#
# Output: results/<tag>_reaudit.csv (separate file, does not touch
# multiseed_regret.csv) + copies the selected best model to
# models/<tag>_model.pth (same destination convention as multi_seed.py).

import os
import sys
import csv
import argparse
import shutil

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import STATE_SIZE, ACTION_SIZE
from models.q_network import QNetwork
from models.dual_q_network import DualQNetwork
from utils.policy_audit import build_mc_table, SCENARIOS, REGRET_MAX_PCT
from utils.multi_seed import regret_per_scenario


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True,
                     help="Checkpoint tag, e.g. 'dqn' for models/dqn_seed<k>.pth")
    ap.add_argument("--seeds", type=str, required=True,
                     help="Comma-separated seed indices that were actually "
                          "trained and saved, e.g. 0,1,2")
    ap.add_argument("--agent", choices=["dqn", "ddqn", "crddqn"], required=True)
    ap.add_argument("--risk-lambda", type=float, default=1.0,
                     help="Only used if --agent crddqn (dual-head combination "
                          "weight). Must match the risk_lambda the checkpoint "
                          "was actually trained with.")
    args = ap.parse_args()

    is_dual = args.agent == "crddqn"
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    scen_names = [name for _, _, name in SCENARIOS]

    mc_table = build_mc_table(risk_lambda=args.risk_lambda if is_dual else 1.0)

    rows = []
    worst_per_seed = {}
    diversity_per_seed = {}

    for seed in seeds:
        ckpt_path = f"models/{args.tag}_seed{seed}.pth"
        if not os.path.exists(ckpt_path):
            print(f"SKIP: {ckpt_path} not found")
            continue

        if is_dual:
            net = DualQNetwork(STATE_SIZE, ACTION_SIZE)
        else:
            net = QNetwork(STATE_SIZE, ACTION_SIZE)
        net.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        net.eval()

        regrets, doms, dominant = regret_per_scenario(
            net, mc_table, is_dual=is_dual, risk_lambda=args.risk_lambda)

        worst = max(regrets.values())
        diversity = len(set(dominant.values()))
        worst_per_seed[seed] = worst
        diversity_per_seed[seed] = diversity

        verdict = "SEHAT" if worst <= REGRET_MAX_PCT else "TIDAK SEHAT"
        rows.append([args.tag, seed] + [f"{regrets[n]:.1f}" for n in scen_names]
                    + [f"{worst:.1f}", f"{diversity}/6", verdict])
        print(f"seed {seed}: worst={worst:.1f}%  diversity={diversity}/6  {verdict}  "
              f"(dominant actions: {dominant})")

    if not worst_per_seed:
        print("No checkpoints found -- nothing to audit.")
        return

    candidates = [s for s in worst_per_seed if worst_per_seed[s] <= REGRET_MAX_PCT]
    if candidates:
        best_s = min(candidates, key=lambda s: worst_per_seed[s])
        note = (f"diversity={diversity_per_seed[best_s]}/6, worst regret "
                f"{worst_per_seed[best_s]:.1f}% <= {REGRET_MAX_PCT:.0f}% ceiling "
                f"({len(candidates)}/{len(worst_per_seed)} seeds SEHAT)")
    else:
        best_s = min(worst_per_seed, key=lambda s: worst_per_seed[s])
        note = (f"WARNING: no seed reached worst regret<={REGRET_MAX_PCT:.0f}% "
                f"(best available: {worst_per_seed[best_s]:.1f}%) -- fell back "
                f"to lowest worst-case regret only")

    print(f"\nBEST SEED for {args.tag}: seed {best_s}  ({note})")

    src = f"models/{args.tag}_seed{best_s}.pth"
    dst = f"models/{args.tag}_model.pth"
    shutil.copyfile(src, dst)
    print(f"Copied {src} -> {dst}")

    os.makedirs("results", exist_ok=True)
    out_path = f"results/{args.tag}_reaudit.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["job", "seed"] + scen_names + ["worst", "diversity", "verdict"])
        w.writerows(rows)
        w.writerow([])
        w.writerow(["best_seed", "job", "seed", "worst_regret", "diversity", "note",
                    "src_model", "dst_model"])
        w.writerow(["best_seed", args.tag, best_s, f"{worst_per_seed[best_s]:.1f}",
                    f"{diversity_per_seed[best_s]}/6", note, src, dst])
    print(f"Saved audit table to {out_path}")


if __name__ == "__main__":
    main()
