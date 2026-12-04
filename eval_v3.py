"""[v3] Evaluate every policy on the 90 evaluation traces (9 scenarios x seeds 0-9) by exact replay.
Writes results/v3_eval_runs.csv (one row per policy x scenario x run) and results/v3_eval_summary.json."""
import glob, json, os, pickle, csv
import numpy as np
import torch
torch.set_num_threads(1)
from scipy.stats import wilcoxon
from replay_v3 import load_trace, replay
from main_v3 import Policy
from models.q_network import QNetwork
from models.dual_q_network import DualQNetwork
from config import STATE_SIZE, ACTION_SIZE

SC = ['50_low', '50_high', '100_low', '100_high', '150_low', '150_high', 'D1', 'D2', 'D3']
traces = {(sc, s): load_trace(f'results/trace_{sc}_{s}.csv') for sc in SC for s in range(10)}

pols = {f'static{t}': Policy('static', tau=t) for t in (2, 3, 5, 8, 10, 15)}
rule = json.load(open('results/rule_tuning_v3.json'))['selected']
a, t = rule[4:].split('_'); pols['rule'] = Policy('rule', a_min=int(a), tau_max=int(t))
pols['xgb'] = Policy('xgb', xgb=pickle.load(open('models/xgb_v3.pkl', 'rb')))

def load_net(path, dual):
    n = DualQNetwork(STATE_SIZE, ACTION_SIZE) if dual else QNetwork(STATE_SIZE, ACTION_SIZE)
    n.load_state_dict(torch.load(path, map_location='cpu')); n.eval(); return n

selected = {}
for tag, dual, lam in [('dqn', False, 1.0), ('ddqn', False, 1.0), ('crddqn_l1', True, 1.0), ('crddqn_l1.5', True, 1.5)]:
    js = sorted(glob.glob(f'results/v3_train_{tag}_seed*.json'))
    for j in js:
        d = json.load(open(j))
        pols[f'{tag}_s{d["seed"]}'] = Policy('rl', net=load_net(f'models/v3_{tag}_seed{d["seed"]}.pth', dual), lam=lam)
    if js:
        best = min((json.load(open(j)) for j in js), key=lambda d: d['final_regret'])
        selected[tag] = f'{tag}_s{best["seed"]}'

rows = []
for name, p in pols.items():
    for (sc, s), tr in traces.items():
        r = replay(tr, s, p, lam_eval=1.5)
        rows.append(dict(policy=name, scenario=sc, run=s, **r))
with open('results/v3_eval_runs.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def get(name, sc, k):
    return np.array([r[k] for r in rows if r['policy'] == name and r['scenario'] == sc])

summary = {'selected': selected, 'rule': rule, 'scen': {}}
for sc in SC:
    st = {f'static{t}': get(f'static{t}', sc, 'J').mean() for t in (2, 3, 5, 8, 10, 15)}
    best_static = min(st, key=st.get)
    summary['scen'][sc] = {'best_static': best_static}
    for name in pols:
        summary['scen'][sc][name] = {k: [float(get(name, sc, k).mean()), float(get(name, sc, k).std(ddof=1))]
                                     for k in ('J', 'J_lam', 'FR', 'sync_rate', 'mean_age_at_mig', 'tau_mean')}
json.dump(summary, open('results/v3_eval_summary.json', 'w'), indent=1)

# ---------- print ----------
show = ['static5', 'BEST_STATIC', 'rule', 'xgb'] + [selected[k] for k in ('dqn', 'ddqn', 'crddqn_l1', 'crddqn_l1.5') if k in selected]
print('J (lambda=1) mean over 10 runs; [FR%, syncs/step]')
print(f"{'scen':9}" + ''.join(f'{s[:14]:>22}' for s in show))
for sc in SC:
    line = f'{sc:9}'
    for s in show:
        nm = summary['scen'][sc]['best_static'] if s == 'BEST_STATIC' else s
        v = summary['scen'][sc][nm]
        line += f"{v['J'][0]:9.4f} [{100*v['FR'][0]:4.1f},{v['sync_rate'][0]:.2f}]" + (f'({nm[6:]})' if s == 'BEST_STATIC' else '  ')
    print(line)
print('\nPaired Wilcoxon on J (row minus best static of that scenario / minus static5); n=10')
for s in show[2:]:
    out = []
    for sc in SC:
        b = summary['scen'][sc]['best_static']
        d1 = get(s, sc, 'J') - get(b, sc, 'J')
        try: p = wilcoxon(d1).pvalue
        except ValueError: p = 1.0
        out.append(f'{sc}:{100*d1.mean()/get(b, sc, "J").mean():+.1f}%(p={p:.3f})')
    print(s, ' '.join(out))
