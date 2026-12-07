# Revision experiments (IEEE Access, Dec 2026)

Experiments requested in the pre-submission review, run on top of the v3
pipeline (`docs/Catatan_Rerun_v3.md`). Nothing here changes the v3 results:
`train_exp.py` reproduces `train_v3.py` bit for bit for DDQN and CR-DDQN, and
`eval_exp.py` reproduces `results/v3_eval_runs.csv` exactly.

## What is new

| File | Purpose |
|---|---|
| `config.py` (bottom) | `p_fail(age, model)`: linear (v3), convex, concave, logistic, linear with half/double κ. Chosen with `FAIL_MODEL=<name>`. |
| `agents/ablation_agent.py` | DDQN + PER (`ddqn_per`) and two heads without PER (`ddqn_2h`). |
| `train_exp.py` | Same protocol as `train_v3.py`, for every variant, any λ, any failure model. |
| `exp_runner.py` | Runs the jobs in parallel, skips finished ones, logs to `logs/`. |
| `eval_exp.py` | Replays every policy on all traces, per failure model; λ at inference. |
| `analysis_exp.py` | Tables, Wilcoxon + Holm, bootstrap CIs → `results/exp_report.md`. |

## Jobs

| Batch | Content | Jobs | Review items |
|---|---|---|---|
| A (P0) | `ddqn_per`, `ddqn_2h` (λ=1), scalar DDQN with λ=1.5, seeds 0–4; seeds 3–4 for DQN, DDQN, CR-DDQN λ=1 and 1.5 | 23 | R38, R42, R51, R35 |
| B (P0) | failure model convex and concave × {DDQN, CR-DDQN λ=1} × seeds 0–2 | 12 | R20, R21, E09 |
| C (P1) | CR-DDQN λ=0.5 and 2.0, seeds 0–4 | 10 | R58 |
| T | SUMO evaluation traces seeds 10–29 (30 paired runs per scenario) | 180 | R44 |

Batch T is already done and committed. Training jobs take about 45–65 min each
with one CPU thread.

## How to run (VM)

```bash
cd ~/sdn-vanet-controller-sync && git pull
tmux new -s exp
python3 exp_runner.py --list                 # what is done / pending
python3 exp_runner.py --batch A B --jobs 5   # leave one core free
# detach: Ctrl+B then D   |   re-attach: tmux attach -t exp
```

Stopping with Ctrl+C is safe: finished jobs are kept, and the next run
continues with the rest.

When the jobs are done:

```bash
python3 eval_exp.py          # ~5-10 min
python3 analysis_exp.py      # writes results/exp_report.md
git add models results && git commit -m "results: batch A B" && git push
```

## Design notes

* Every alternative failure model equals the linear one at age 7 (p = 0.54),
  so the models change the *shape* of the staleness penalty, not its level.
  The predictive rule is re-tuned for each model on the calibration traces
  (seeds 100–102), with the same grid as in v3.
* "λ at inference" re-weights the two heads of a trained CR-DDQN
  (Q_cost + λ·Q_risk) without retraining; it is compared with a model
  retrained at that λ and with a scalar DDQN trained on the λ-weighted reward.
* RL results are averaged over training seeds per evaluation run, so all
  comparisons are paired over runs (common traces and failure draws).
