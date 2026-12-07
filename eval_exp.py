"""[exp 2026-12] Evaluate every policy and checkpoint on the v3 SUMO traces by exact replay.

For each failure model (config.FAIL_MODELS) it evaluates
  - fixed intervals tau in ACTION_SPACE,
  - the predictive rule, re-tuned for that failure model on the calibration
    traces (seeds 100-102, same grid as the v3 tuning),
  - XGBoost (linear model only: it was trained on that model),
  - every RL checkpoint whose training JSON (results/v3_train_*.json) lists
    that failure model, at its own lambda,
  - "lambda at inference" (linear only): two-head checkpoints trained at one
    lambda and evaluated with another, without retraining.
All policies see the same traces (9 scenarios x every seed with a trace in all 9) and the same
failure draws (common random numbers), so every comparison is paired by run.

usage: python3 eval_exp.py [--fail-models linear convex ...] [--workers N]
output: results/exp_eval_runs.csv (one row per policy x scenario x run),
        results/exp_rule_tuning.json
"""
import argparse, csv, glob, json, os, pickle, re
from multiprocessing import Pool

import numpy as np
import torch
torch.set_num_threads(1)

from config import ACTION_SPACE, STATE_SIZE, ACTION_SIZE, FAIL_MODELS
from replay_v3 import load_trace, replay
from models.q_network import QNetwork
from models.dual_q_network import DualQNetwork

SC = ['50_low', '50_high', '100_low', '100_high', '150_low', '150_high', 'D1', 'D2', 'D3']
def _trace_seeds():
    import glob as _g
    have = {}
    for f in _g.glob('results/trace_*_*.csv'):
        sc, sd = f[len('results/trace_'):-4].rsplit('_', 1)
        have.setdefault(sc, set()).add(int(sd))
    common = set.intersection(*(have.get(sc, set()) for sc in SC)) if have else set()
    return sorted(common)


EVAL_SEEDS = _trace_seeds()   # seeds 0-9 from v3, plus any extra traces made by exp_runner.py --batch T
CAL_SEEDS = (100, 101, 102)
RULE_GRID = [(a, t) for a in (2, 3, 5, 8, 10) for t in (5, 8, 10, 15) if a < t]
LAMBDA_INFER = {1.0: (0.5, 1.5, 2.0, 3.0), 1.5: (1.0,)}   # trained lambda -> extra inference lambdas

_TRACES = {}


def traces(kind):
    if kind not in _TRACES:
        if kind == 'eval':
            _TRACES[kind] = {(sc, s): load_trace(f'results/trace_{sc}_{s}.csv') for sc in SC for s in EVAL_SEEDS}
        else:
            _TRACES[kind] = {(sc, s): load_trace(f'results/cal_static5_{sc}_{s}.csv') for sc in SC for s in CAL_SEEDS}
    return _TRACES[kind]


class Policy:
    """Same decision rules as main_v3.Policy (without importing SUMO/Mininet)."""

    def __init__(self, kind, tau=5, net=None, lam=1.0, xgb=None, a_min=5, tau_max=15):
        self.kind, self.tau, self.net, self.lam, self.xgb = kind, tau, net, lam, xgb
        self.a_min, self.tau_max = a_min, tau_max

    def act(self, raw, norm):
        if self.kind == 'static':
            return self.tau
        if self.kind == 'rule':
            return self.a_min if raw[4] >= 1 else self.tau_max
        if self.kind == 'xgb':
            enc = self.xgb['model'].predict(norm.reshape(1, -1))[0]
            return int(self.xgb['classes'][int(enc)])
        with torch.no_grad():
            out = self.net(torch.as_tensor(norm).unsqueeze(0))
            q = out[0] + self.lam * out[1] if isinstance(out, tuple) else out
        return ACTION_SPACE[int(q.argmax(1).item())]


def tune_rule(fm):
    grid = {}
    for a, t in RULE_GRID:
        p = Policy('rule', a_min=a, tau_max=t)
        grid[f'rule{a}_{t}'] = float(np.mean([replay(tr, s, p, fail_model=fm)['J'] for (sc, s), tr in traces('cal').items()]))
    best = min(grid, key=grid.get)
    return best, grid


def load_net(tag, seed, dual):
    n = DualQNetwork(STATE_SIZE, ACTION_SIZE) if dual else QNetwork(STATE_SIZE, ACTION_SIZE)
    n.load_state_dict(torch.load(f'models/v3_{tag}_seed{seed}.pth', map_location='cpu')); n.eval()
    return n


def rl_units(fm):
    units = []
    for path in sorted(glob.glob('results/v3_train_*_seed*.json')):
        d = json.load(open(path))
        tag, seed = d['tag'], int(d['seed'])
        if d.get('fail_model', 'linear') != fm:
            continue
        dual = d.get('dual', tag.startswith(('crddqn', 'ddqn_2h')))
        lam = float(d.get('lambda', 1.0))
        family = re.sub(r'__fm-.*$', '', tag)
        units.append(dict(kind='rl', fm=fm, family=family, tag=tag, seed=seed, dual=dual,
                          lam_train=lam, lam_infer=lam))
        if dual and fm == 'linear':
            for li in LAMBDA_INFER.get(lam, ()):
                units.append(dict(kind='rl', fm=fm, family=f'{family}@infer{li:g}', tag=tag, seed=seed,
                                  dual=True, lam_train=lam, lam_infer=li))
    return units


def run_unit(u):
    if u['kind'] == 'static':
        p = Policy('static', tau=u['tau'])
    elif u['kind'] == 'rule':
        p = Policy('rule', a_min=u['a_min'], tau_max=u['tau_max'])
    elif u['kind'] == 'xgb':
        p = Policy('xgb', xgb=pickle.load(open('models/xgb_v3.pkl', 'rb')))
    else:
        p = Policy('rl', net=load_net(u['tag'], u['seed'], u['dual']), lam=u['lam_infer'])
    rows = []
    for (sc, s), tr in traces('eval').items():
        r = replay(tr, s, p, fail_model=u['fm'])
        rows.append(dict(fail_model=u['fm'], family=u['family'], seed=u.get('seed', ''),
                         lam_train=u.get('lam_train', ''), lam_infer=u.get('lam_infer', ''),
                         scenario=sc, run=s, J=r['J'], sync_term=r['sync_term'], fail_term=r['fail_term'],
                         FR=r['FR'], sync_rate=r['sync_rate'], M=r['M'], F=r['F'],
                         mean_age_at_mig=r['mean_age_at_mig'], tau_mean=r['tau_mean']))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fail-models', nargs='+', default=list(FAIL_MODELS))
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    tuning, units = {}, []
    for fm in a.fail_models:
        best, grid = tune_rule(fm)
        tuning[fm] = dict(selected=best, grid=grid)
        am, tm = map(int, best[4:].split('_'))
        print(f'[{fm}] rule tuned on calibration traces: {best} (J={grid[best]:.4f})', flush=True)
        units += [dict(kind='static', fm=fm, family=f'static{t}', tau=t) for t in ACTION_SPACE]
        units.append(dict(kind='rule', fm=fm, family='rule', a_min=am, tau_max=tm))
        if fm == 'linear':
            units.append(dict(kind='xgb', fm=fm, family='xgb'))
        rl = rl_units(fm)
        units += rl
        print(f'[{fm}] {len(rl)} RL policy units', flush=True)
    json.dump(tuning, open('results/exp_rule_tuning.json', 'w'), indent=1)

    print(f'evaluation seeds: {EVAL_SEEDS[0]}-{EVAL_SEEDS[-1]} ({len(EVAL_SEEDS)} per scenario)', flush=True)
    print(f'replaying {len(units)} policies x {len(SC) * len(EVAL_SEEDS)} traces with {a.workers} workers ...', flush=True)
    with Pool(a.workers) as pool:
        rows = [r for chunk in pool.imap(run_unit, units, chunksize=1) for r in chunk]
    with open('results/exp_eval_runs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'wrote results/exp_eval_runs.csv ({len(rows)} rows)')


if __name__ == '__main__':
    main()
