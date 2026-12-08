"""[exp 2026-12] Figures for the revision (reads results/exp_eval_runs.csv).

fig_exp_pareto.png   : failure ratio vs. synchronisation rate for CR-DDQN
                       retrained at each lambda and the lambda=1 model
                       re-weighted at inference, with DDQN (lambda 1, 1.5),
                       the predictive rule and the best fixed interval
                       (mean over the 9 scenarios, linear failure model)
fig_exp_failmodels.png: cost reduction vs. the best fixed interval under each
                       failure model (predictive rule, DDQN, CR-DDQN)
usage: python3 plot_exp.py  -> results/figs_exp/
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'figure.dpi': 300, 'savefig.bbox': 'tight'})
OUT = 'results/figs_exp'; os.makedirs(OUT, exist_ok=True)
df = pd.read_csv('results/exp_eval_runs.csv')
SC = ['50_low', '50_high', '100_low', '100_high', '150_low', '150_high', 'D1', 'D2', 'D3']


def mean_of(fm, fam, col):
    r = df[(df.fail_model == fm) & (df.family == fam)]
    return r.groupby('scenario')[col].mean().reindex(SC).mean() if len(r) else np.nan


def best_static(fm, col):
    st = df[(df.fail_model == fm) & df.family.str.match(r'^static\d+$')]
    g = st.groupby(['scenario', 'family']).J.mean().reset_index()
    best = g.loc[g.groupby('scenario').J.idxmin()]
    vals = [st[(st.scenario == r.scenario) & (st.family == r.family)][col].mean() for r in best.itertuples()]
    return float(np.mean(vals))


# ---- Pareto
fig, ax = plt.subplots(figsize=(3.5, 3.0))
ret = [(l, f'crddqn_l{l:g}') for l in (0.5, 1.0, 1.5, 2.0)]
inf = [(l, 'crddqn_l1' if l == 1.0 else f'crddqn_l1@infer{l:g}') for l in (0.5, 1.0, 1.5, 2.0, 3.0)]
for pts, lab, st in ((ret, 'CR-DDQN, retrained per λ', dict(marker='o', ls='-', color='#D55E00')),
                     (inf, 'CR-DDQN λ=1, re-weighted at inference', dict(marker='s', ls='--', color='#0072B2', mfc='white'))):
    xs = [mean_of('linear', f, 'sync_rate') for _, f in pts]; ys = [100 * mean_of('linear', f, 'FR') for _, f in pts]
    ax.plot(xs, ys, label=lab, ms=4, lw=1, **st)
    for (l, _), x, y in zip(pts, xs, ys):
        ax.annotate(f'{l:g}', (x, y), textcoords='offset points', xytext=(3, 3 if st['marker'] == 'o' else -8),
                    fontsize=6, color=st['color'])
for fam, lab, mk, c in (('ddqn', 'DDQN (λ=1)', '^', '#009E73'), ('ddqn_l1.5', 'DDQN (λ=1.5)', 'v', '#009E73'),
                        ('rule', 'Predictive rule', 'D', '#555555')):
    ax.plot(mean_of('linear', fam, 'sync_rate'), 100 * mean_of('linear', fam, 'FR'), mk, color=c, ms=4,
            mfc='white' if fam == 'ddqn_l1.5' else c, label=lab)
ax.plot(best_static('linear', 'sync_rate'), 100 * best_static('linear', 'FR'), 'X', color='k', ms=5, label='Best fixed interval')
ax.set_xlabel('Synchronizations per step'); ax.set_ylabel('Migration failure ratio (%)')
ax.grid(alpha=0.3, lw=0.4); ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.savefig(f'{OUT}/fig_exp_pareto.png'); fig.savefig(f'{OUT}/fig_exp_pareto.pdf'); plt.close(fig)

# ---- failure models
fms = ['linear', 'convex', 'concave', 'logistic', 'linear_k0.035', 'linear_k0.14']
names = ['Linear\n(v3)', 'Convex', 'Concave', 'Logistic', 'Linear\nκ/2', 'Linear\n2κ']
fig, ax = plt.subplots(figsize=(3.5, 2.2))
w = 0.26
for i, (fam, lab, c, h) in enumerate((('rule', 'Predictive rule', '#999999', ''), ('ddqn', 'DDQN', '#009E73', '///'),
                                      ('crddqn_l1', 'CR-DDQN (λ=1)', '#D55E00', '...'))):
    vals = []
    for fm in fms:
        r = df[(df.fail_model == fm) & (df.family == fam)]
        if r.empty:
            vals.append(np.nan); continue
        st = df[(df.fail_model == fm) & df.family.str.match(r'^static\d+$')].groupby(['scenario', 'family']).J.mean()
        best = st.groupby('scenario').min()
        pol = r.groupby('scenario').J.mean()
        vals.append(float((100 * (pol - best) / best).reindex(SC).mean()))
    ax.bar(np.arange(len(fms)) + (i - 1) * w, vals, w, label=lab, color=c, hatch=h, edgecolor='k', lw=0.4)
ax.axhline(0, color='k', lw=0.5)
ax.set_xticks(np.arange(len(fms))); ax.set_xticklabels(names)
ax.set_ylabel('Joint cost vs. best fixed\ninterval (%, mean of 9 scenarios)')
ax.grid(axis='y', alpha=0.3, lw=0.4); ax.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0))
fig.savefig(f'{OUT}/fig_exp_failmodels.png'); fig.savefig(f'{OUT}/fig_exp_failmodels.pdf'); plt.close(fig)
print('wrote', OUT)

# ---- main comparison: joint cost relative to the best fixed interval, per scenario, 95% bootstrap CI
lin = df[df.fail_model == 'linear']
avg = lin.groupby(['family', 'scenario', 'run']).J.mean()
st = lin[lin.family.str.match(r'^static\d+$')].groupby(['scenario', 'family']).J.mean()
best_fam = st.groupby('scenario').idxmin()
rng = np.random.default_rng(7)
fams = (('xgb', 'XGBoost', '#E69F00', '///'), ('rule', 'Predictive rule', '#999999', ''),
        ('crddqn_l1', 'CR-DDQN (λ=1)', '#D55E00', '...'))
fig, ax = plt.subplots(figsize=(7.16, 2.4))
w = 0.26
labels = ['50-low', '50-high', '100-low', '100-high', '150-low', '150-high', 'D1', 'D2', 'D3']
for i, (fam, lab, c, h) in enumerate(fams):
    m, lo, hi = [], [], []
    for sc in SC:
        b = avg.loc[best_fam[sc][1], sc].to_numpy(); x = avg.loc[fam, sc].to_numpy()
        rel = 100 * (x.mean() - b.mean()) / b.mean()
        idx = rng.integers(0, len(x), (5000, len(x)))
        boot = 100 * (x[idx].mean(1) - b[idx].mean(1)) / b[idx].mean(1)
        m.append(rel); lo.append(rel - np.percentile(boot, 2.5)); hi.append(np.percentile(boot, 97.5) - rel)
    ax.bar(np.arange(9) + (i - 1) * w, m, w, yerr=[lo, hi], label=lab, color=c, hatch=h, edgecolor='k', lw=0.4,
           error_kw=dict(lw=0.6, capsize=1.5))
ax.axhline(0, color='k', lw=0.5)
ax.set_xticks(np.arange(9)); ax.set_xticklabels(labels)
ax.set_ylabel('Joint cost vs. best fixed\ninterval (%)')
ax.grid(axis='y', alpha=0.3, lw=0.4); ax.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0))
fig.savefig(f'{OUT}/fig_exp_main.png'); fig.savefig(f'{OUT}/fig_exp_main.pdf'); plt.close(fig)
print('wrote fig_exp_main')
