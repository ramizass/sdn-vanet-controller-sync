"""[v3] Seed-pooled analysis + figures from results/v3_eval_runs.csv (written by eval_v3.py)."""
import csv, json, glob, os
import numpy as np
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

SC = ['50_low', '50_high', '100_low', '100_high', '150_low', '150_high', 'D1', 'D2', 'D3']
SCL = ['50-low', '50-high', '100-low', '100-high', '150-low', '150-high', 'D1', 'D2', 'D3']
rows = list(csv.DictReader(open('results/v3_eval_runs.csv')))
for r in rows:
    for k in ('J', 'J_lam', 'FR', 'sync_rate', 'mean_age_at_mig', 'tau_mean'):
        r[k] = float(r[k])
    r['run'] = int(r['run'])
pols = sorted(set(r['policy'] for r in rows))
V = {}
for r in rows:
    V.setdefault((r['policy'], r['scenario']), {})[r['run']] = r
ALG = {'DQN': 'dqn', 'DDQN': 'ddqn', 'CR-DDQN (λ=1)': 'crddqn_l1', 'CR-DDQN (λ=1.5)': 'crddqn_l1.5'}
seeds = {a: sorted(p for p in pols if p.startswith(t + '_s')) for a, t in ALG.items()}

def arr(pol, sc, k='J'):
    return np.array([V[(pol, sc)][i][k] for i in range(10)])

def alg_arr(a, sc, k='J'):          # seed-averaged per evaluation run
    return np.mean([arr(p, sc, k) for p in seeds[a]], axis=0)

def best_static(sc):
    st = {f'static{t}': arr(f'static{t}', sc).mean() for t in (2, 3, 5, 8, 10, 15)}
    return min(st, key=st.get)

def test(x, y):
    d = x - y
    try: p = wilcoxon(d).pvalue
    except ValueError: p = 1.0
    return 100 * d.mean() / y.mean(), p, int((d < 0).sum())

out = {'seeds': seeds, 'table': {}, 'tests': {}, 'per_seed': {}}
METHODS = ['Static τ=5', 'Best static', 'Predictive rule', 'XGBoost'] + list(ALG)
def series(m, sc, k='J'):
    if m == 'Static τ=5': return arr('static5', sc, k)
    if m == 'Best static': return arr(best_static(sc), sc, k)
    if m == 'Predictive rule': return arr('rule', sc, k)
    if m == 'XGBoost': return arr('xgb', sc, k)
    return alg_arr(m, sc, k)

lines = ['| Scenario | ' + ' | '.join(METHODS) + ' |', '|---|' + '---|' * len(METHODS)]
for sc, lab in zip(SC, SCL):
    out['table'][sc] = {m: {k: float(series(m, sc, k).mean()) for k in ('J', 'J_lam', 'FR', 'sync_rate', 'mean_age_at_mig')}
                        for m in METHODS}
    out['table'][sc]['best_static_tau'] = best_static(sc)
    Js = {m: out['table'][sc][m]['J'] for m in METHODS}
    lo = min(Js.values())
    cell = lambda m: (f"**{Js[m]:.4f}**" if Js[m] == lo else f"{Js[m]:.4f}") + \
        f" ({100*out['table'][sc][m]['FR']:.0f}%, {out['table'][sc][m]['sync_rate']:.2f})"
    lines.append(f'| {lab} | ' + ' | '.join(cell(m) for m in METHODS) + ' |')
open('results/v3_table_main.md', 'w').write(
    'Mean joint cost per step J (λ=1) over 10 evaluation runs; RL = mean of 3 training seeds. '
    'In brackets: migration failure ratio, synchronisations per step. Bold = lowest.\n\n' + '\n'.join(lines))

pairs = [('CR-DDQN (λ=1)', 'Best static'), ('CR-DDQN (λ=1)', 'Predictive rule'), ('CR-DDQN (λ=1)', 'XGBoost'),
         ('CR-DDQN (λ=1)', 'DQN'), ('CR-DDQN (λ=1)', 'DDQN'), ('DDQN', 'DQN'), ('DQN', 'Best static'),
         ('DQN', 'Predictive rule'), ('DDQN', 'Predictive rule'), ('CR-DDQN (λ=1.5)', 'Best static'),
         ('CR-DDQN (λ=1.5)', 'CR-DDQN (λ=1)'), ('Predictive rule', 'Best static')]
tl = []
for a, b in pairs:
    res = {sc: test(series(a, sc), series(b, sc)) for sc in SC}
    out['tests'][f'{a} vs {b}'] = {sc: list(v) for sc, v in res.items()}
    tl.append(f'{a} vs {b}: ' + ', '.join(f'{l} {v[0]:+.1f}% (p={v[1]:.3f}, {v[2]}/10)' for l, (sc, v) in zip(SCL, res.items())))
# risk-weighted objective for the lambda=1.5 agent
res = {sc: test(series('CR-DDQN (λ=1.5)', sc, 'J_lam'), series('CR-DDQN (λ=1)', sc, 'J_lam')) for sc in SC}
out['tests']['J_lambda1.5: CR-DDQN(1.5) vs CR-DDQN(1)'] = {sc: list(v) for sc, v in res.items()}
tl.append('J_λ=1.5, CR-DDQN(λ=1.5) vs CR-DDQN(λ=1): ' + ', '.join(f'{l} {v[0]:+.1f}% (p={v[1]:.3f})' for l, (sc, v) in zip(SCL, res.items())))
res = {sc: test(series('CR-DDQN (λ=1.5)', sc, 'FR'), series('CR-DDQN (λ=1)', sc, 'FR')) for sc in SC}
tl.append('FR, CR-DDQN(λ=1.5) vs CR-DDQN(λ=1): ' + ', '.join(f'{l} {v[0]:+.1f}% (p={v[1]:.3f})' for l, (sc, v) in zip(SCL, res.items())))
open('results/v3_tests.txt', 'w').write('Paired Wilcoxon signed-rank over 10 evaluation runs (RL seed-averaged). '
                                       'Value = mean relative difference of the first method; k/10 = runs where it is lower.\n\n' + '\n'.join(tl))
for a in ALG:
    out['per_seed'][a] = {p: {sc: float(arr(p, sc).mean()) for sc in SC} for p in seeds[a]}
json.dump(out, open('results/v3_analysis.json', 'w'), indent=1, ensure_ascii=False)
print(open('results/v3_table_main.md').read()); print(); print('\n'.join(tl))
print('\nper-seed J:')
for a in ALG:
    for p in seeds[a]:
        print(f'{p:18s}', ' '.join(f'{out["per_seed"][a][p][sc]:.4f}' for sc in SC))

# ---------------- figures ----------------
os.makedirs('figs_v3', exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.linewidth': 0.6})
COL = {'Static τ=5': '#9e9e9e', 'Best static': '#555555', 'Predictive rule': '#8c564b', 'XGBoost': '#1f77b4',
       'DQN': '#ff7f0e', 'DDQN': '#2ca02c', 'CR-DDQN (λ=1)': '#d62728', 'CR-DDQN (λ=1.5)': '#e377c2'}
# Fig A: relative J vs best static
fig, ax = plt.subplots(figsize=(7.16, 2.4), dpi=300)
ms = ['Predictive rule', 'XGBoost', 'DQN', 'DDQN', 'CR-DDQN (λ=1)', 'CR-DDQN (λ=1.5)']
w = 0.13; x = np.arange(len(SC))
for i, m in enumerate(ms):
    rel, err = [], []
    for sc in SC:
        b = series('Best static', sc)
        if m in ALG:
            per = [100 * (arr(p, sc).mean() / b.mean() - 1) for p in seeds[m]]
            rel.append(np.mean(per)); err.append([np.mean(per) - min(per), max(per) - np.mean(per)])
        else:
            rel.append(100 * (series(m, sc).mean() / b.mean() - 1)); err.append([0, 0])
    ax.bar(x + (i - 2.5) * w, rel, w, color=COL[m], label=m, yerr=np.array(err).T, error_kw=dict(lw=0.5, capsize=1))
ax.axhline(0, color='k', lw=0.6)
ax.set_xticks(x); ax.set_xticklabels([f'{l}\n(τ={best_static(sc)[6:]})' for l, sc in zip(SCL, SC)], fontsize=6.5)
ax.set_ylabel('J relative to best\nstatic interval (%)'); ax.grid(axis='y', lw=0.3)
ax.legend(fontsize=6, ncol=6, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig('figs_v3/fig_v3_relative_cost.png'); plt.close(fig)
# Fig B: sync rate vs failure ratio
fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
mk = {'Static τ=5': 's', 'Best static': 'P', 'Predictive rule': 'X', 'XGBoost': '^', 'DQN': 'v', 'DDQN': 'D',
      'CR-DDQN (λ=1)': 'o', 'CR-DDQN (λ=1.5)': 'h'}
for m in METHODS:
    xs = [out['table'][sc][m]['sync_rate'] for sc in SC]; ys = [100 * out['table'][sc][m]['FR'] for sc in SC]
    ax.scatter(xs, ys, marker=mk[m], color=COL[m], s=14, label=m, lw=0.4, edgecolor='k')
ax.set_xlabel('Synchronisations per step'); ax.set_ylabel('Migration failure ratio (%)'); ax.grid(lw=0.3)
ax.legend(fontsize=5.5, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig('figs_v3/fig_v3_sync_vs_failure.png'); plt.close(fig)
# Fig C: mean age of the replicated state at migration time
fig, ax = plt.subplots(figsize=(3.5, 2.3), dpi=300)
for i, m in enumerate(['Best static', 'Predictive rule', 'DQN', 'DDQN', 'CR-DDQN (λ=1)']):
    ax.bar(x + (i - 2) * 0.16, [out['table'][sc][m]['mean_age_at_mig'] for sc in SC], 0.16, color=COL[m], label=m)
ax.set_xticks(x); ax.set_xticklabels(SCL, fontsize=6, rotation=30); ax.set_ylabel('Mean state age at\nmigration (steps)')
ax.legend(fontsize=5.5, frameon=False, ncol=3); ax.grid(axis='y', lw=0.3)
fig.tight_layout(); fig.savefig('figs_v3/fig_v3_age_at_migration.png'); plt.close(fig)
# Fig D: convergence (validation regret vs best fixed interval)
fig, ax = plt.subplots(figsize=(3.5, 2.3), dpi=300)
for a, t in ALG.items():
    cs = []
    for f in sorted(glob.glob(f'results/v3_{t}_seed*_convergence.csv')):
        d = list(csv.DictReader(open(f))); cs.append([float(r['val_regret_pct']) for r in d]); ep = [int(r['episode']) for r in d]
    if not cs: continue
    c = np.array(cs); ax.plot(ep, c.mean(0), color=COL[a], lw=0.9, label=a); ax.fill_between(ep, c.min(0), c.max(0), color=COL[a], alpha=0.15, lw=0)
ax.axhline(0, color='k', lw=0.5); ax.set_xlabel('Training episode'); ax.set_ylabel('Validation cost vs best\nfixed interval (%)')
ax.legend(fontsize=6, frameon=False); ax.grid(lw=0.3)
fig.tight_layout(); fig.savefig('figs_v3/fig_v3_convergence.png'); plt.close(fig)
print('figures ->', os.listdir('figs_v3'))
