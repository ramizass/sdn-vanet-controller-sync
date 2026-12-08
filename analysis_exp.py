"""[exp 2026-12] Statistics and tables for the revision experiments.

Reads results/exp_eval_runs.csv (from eval_exp.py) and writes results/exp_report.md.

Conventions
  * RL families are averaged over their training seeds per (scenario, run), so
    every comparison is paired over the 10 evaluation runs of a scenario.
  * "best static" = the fixed interval with the lowest mean J in that scenario
    (an oracle choice, as in the v3 notes).
  * Tests: two-sided Wilcoxon signed-rank on the paired run differences,
    Holm-corrected within each comparison (its 9 scenarios). With n = 10 runs
    the smallest attainable p is 0.002 (0.018 after Holm over 9).
  * 95% CI of the mean relative difference: percentile bootstrap over runs
    (10,000 resamples, fixed seed).
usage: python3 analysis_exp.py
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SC = ['50_low', '50_high', '100_low', '100_high', '150_low', '150_high', 'D1', 'D2', 'D3']
RNG = np.random.default_rng(12345)
OUT = []


def say(s=''):
    print(s); OUT.append(s)


def holm(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p); adj = np.empty(n); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (n - k) * p[i])); adj[i] = run
    return adj


def wil(d):
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return 1.0
    try:
        return float(wilcoxon(d, zero_method='zsplit').pvalue)
    except ValueError:
        return 1.0


def boot_ci(a, b):
    a, b = np.asarray(a), np.asarray(b); n = len(a)
    idx = RNG.integers(0, n, size=(10000, n))
    rel = 100 * (a[idx].mean(1) - b[idx].mean(1)) / b[idx].mean(1)
    return np.percentile(rel, [2.5, 97.5])


def load():
    df = pd.read_csv('results/exp_eval_runs.csv')
    df['J15'] = df.sync_term + 1.5 * df.fail_term
    seeds = df.groupby(['fail_model', 'family']).seed.nunique()
    avg = df.groupby(['fail_model', 'family', 'scenario', 'run'], as_index=False)[
        ['J', 'J15', 'FR', 'sync_rate', 'sync_term', 'fail_term', 'mean_age_at_mig']].mean()
    # best static per (fail model, scenario)
    st = avg[avg.family.str.match(r'^static\d+$')]
    best = st.groupby(['fail_model', 'scenario', 'family']).J.mean().reset_index()
    best = best.loc[best.groupby(['fail_model', 'scenario']).J.idxmin()]
    rows = []
    for _, b in best.iterrows():
        r = avg[(avg.fail_model == b.fail_model) & (avg.scenario == b.scenario) & (avg.family == b.family)].copy()
        r['family'] = 'best_static'; r['best_tau'] = int(b.family[6:]); rows.append(r)
    avg = pd.concat([avg] + rows, ignore_index=True)
    return avg, seeds


def series(avg, fm, fam, sc, col='J'):
    r = avg[(avg.fail_model == fm) & (avg.family == fam) & (avg.scenario == sc)].sort_values('run')
    return r[col].to_numpy()


def have(avg, fm, fam):
    return ((avg.fail_model == fm) & (avg.family == fam)).any()


def compare_section(avg, fm, pairs, col='J', title=''):
    tests = []
    for a, b in pairs:
        if not (have(avg, fm, a) and have(avg, fm, b)):
            continue
        for sc in SC:
            x, y = series(avg, fm, a, sc, col), series(avg, fm, b, sc, col)
            if len(x) == 0 or len(y) == 0:
                continue
            rel = 100 * (x.mean() - y.mean()) / y.mean()
            lo, hi = boot_ci(x, y)
            tests.append(dict(a=a, b=b, sc=sc, rel=rel, lo=lo, hi=hi, wins=int((x < y).sum()),
                              n=len(x), p=wil(x - y)))
    if not tests:
        return
    padj = np.empty(len(tests))
    for pair in dict.fromkeys((t['a'], t['b']) for t in tests):
        ix = [i for i, t in enumerate(tests) if (t['a'], t['b']) == pair]
        padj[ix] = holm([tests[i]['p'] for i in ix])
    say(f'\n### {title}\n')
    say(f'Relative difference of mean {col} (A vs B), 95% bootstrap CI, runs where A < B, '
        f'Holm-adjusted p within each row (the {len(SC)} scenarios of one comparison). ** p_adj < 0.05, * raw p < 0.05.\n')
    say('| A vs B | ' + ' | '.join(SC) + ' |')
    say('|---|' + '---|' * len(SC))
    for a, b in dict.fromkeys((t['a'], t['b']) for t in tests):
        cells = []
        for sc in SC:
            t = next((t for t, pa in zip(tests, padj) if t['a'] == a and t['b'] == b and t['sc'] == sc), None)
            if t is None:
                cells.append('–'); continue
            pa = padj[tests.index(t)]
            mark = '**' if pa < 0.05 else ('*' if t['p'] < 0.05 else '')
            cells.append(f"{t['rel']:+.1f}%{mark} [{t['lo']:+.1f},{t['hi']:+.1f}] {t['wins']}/{t['n']}")
        say(f'| {a} vs {b} | ' + ' | '.join(cells) + ' |')


def main_table(avg, seeds, fm, fams, title):
    fams = [f for f in fams if have(avg, fm, f)]
    say(f'\n### {title}\n')
    say(f'Mean J (lambda = 1) per step over {avg.run.nunique()} runs; below: failure ratio % / syncs per step. '
        'RL rows are averaged over n training seeds.\n')
    say('| scenario | ' + ' | '.join((f"{f} (n={seeds[(fm, f)]})" if seeds.get((fm, f), 0) > 1 else f) for f in fams) + ' |')
    say('|---|' + '---|' * len(fams))
    for sc in SC:
        cells = []
        for f in fams:
            r = avg[(avg.fail_model == fm) & (avg.family == f) & (avg.scenario == sc)]
            extra = f" (τ={int(r.best_tau.iloc[0])})" if f == 'best_static' else ''
            cells.append(f"{r.J.mean():.4f}{extra}<br>{100 * r.FR.mean():.1f} / {r.sync_rate.mean():.3f}")
        say(f'| {sc} | ' + ' | '.join(cells) + ' |')


def lam_sweep(avg, seeds):
    """Retrained CR-DDQN at each lambda vs. the lambda=1 model re-weighted at inference."""
    lin = avg[avg.fail_model == 'linear']
    pts = []
    for lam in (0.5, 1.0, 1.5, 2.0, 3.0):
        for kind, fam in (('retrained', f'crddqn_l{lam:g}'),
                          ('inference', 'crddqn_l1' if lam == 1.0 else f'crddqn_l1@infer{lam:g}')):
            if have(avg, 'linear', fam):
                pts.append((lam, kind, fam))
    if len(pts) < 3:
        return
    say('\n### Lambda sweep: retrained vs. re-weighted at inference (mean over the 9 scenarios)\n')
    say('J_lam = sync term + lam x failure term, the objective each policy targets. '
        'Inference rows use the lambda = 1 checkpoints (5 seeds) with Q_cost + lam*Q_risk.\n')
    say('| lambda | policy | failure ratio % | syncs per step | J (lambda=1) | J_lambda |')
    say('|---|---|---|---|---|---|')
    for lam, kind, fam in pts:
        r = lin[lin.family == fam]
        jl = (r.sync_term + lam * r.fail_term).mean()
        say(f'| {lam:g} | {kind} ({fam}) | {100 * r.FR.mean():.1f} | {r.sync_rate.mean():.3f} | {r.J.mean():.4f} | {jl:.4f} |')
    for lam in (0.5, 2.0):
        a, b = f'crddqn_l1@infer{lam:g}', f'crddqn_l{lam:g}'
        if have(avg, 'linear', a) and have(avg, 'linear', b):
            col = f'J{lam:g}'
            lin_ = avg.copy(); lin_[col] = lin_.sync_term + lam * lin_.fail_term
            compare_section(lin_, 'linear', [(a, b)], col=col,
                            title=f'Objective J(lambda = {lam:g}): inference-time vs. retrained')


def seed_spread(df_raw, fm, fams):
    say('\n### Seed variability (linear model)\n')
    say('Range of the per-seed mean J over the 90 runs (max − min, % of the family mean).\n')
    say('| family | seeds | mean J | per-seed range |')
    say('|---|---|---|---|')
    for f in fams:
        r = df_raw[(df_raw.fail_model == fm) & (df_raw.family == f)]
        if r.empty or r.seed.nunique() < 2:
            continue
        per = r.groupby('seed').J.mean()
        say(f'| {f} | {len(per)} | {per.mean():.4f} | {100 * (per.max() - per.min()) / per.mean():.1f}% |')


def main():
    avg, seeds = load()
    raw = pd.read_csv('results/exp_eval_runs.csv')
    say('# Revision experiments: results report\n')
    say('Source: results/exp_eval_runs.csv. Failure models present: ' + ', '.join(sorted(avg.fail_model.unique())) + '.')

    say('\n## 1. Main comparison (linear failure model)')
    main_table(avg, seeds, 'linear',
               ['best_static', 'rule', 'xgb', 'dqn', 'ddqn', 'ddqn_per', 'ddqn_2h_l1', 'crddqn_l1', 'crddqn_l1.5'],
               'Joint cost by policy')
    compare_section(avg, 'linear', [('crddqn_l1', 'best_static'), ('crddqn_l1', 'rule'), ('crddqn_l1', 'xgb'),
                                    ('ddqn', 'best_static'), ('ddqn', 'rule')],
                    title='Adaptive policies vs. non-learning baselines')

    say('\n## 2. Ablation of the CR-DDQN components (lambda = 1)')
    compare_section(avg, 'linear', [('ddqn', 'dqn'), ('ddqn_per', 'ddqn'), ('ddqn_2h_l1', 'ddqn'),
                                    ('crddqn_l1', 'ddqn_per'), ('crddqn_l1', 'ddqn_2h_l1'), ('crddqn_l1', 'ddqn')],
                    title='Double target, PER and two heads')

    say('\n## 3. Risk weight lambda')
    main_table(avg, seeds, 'linear',
               ['ddqn', 'crddqn_l1', 'crddqn_l1@infer1.5', 'crddqn_l1.5', 'ddqn_l1.5',
                'crddqn_l0.5', 'crddqn_l2', 'crddqn_l1@infer2', 'crddqn_l1.5@infer1'],
               'Operating points (J at lambda = 1; failure ratio / syncs per step)')
    compare_section(avg, 'linear', [('crddqn_l1.5', 'crddqn_l1'), ('ddqn_l1.5', 'ddqn'),
                                    ('crddqn_l1@infer1.5', 'crddqn_l1'), ('crddqn_l1.5', 'ddqn_l1.5'),
                                    ('crddqn_l1@infer1.5', 'crddqn_l1.5'), ('crddqn_l1@infer1.5', 'ddqn_l1.5')],
                    col='FR', title='Failure ratio: retrained vs. scalar vs. inference-time lambda')
    compare_section(avg, 'linear', [('crddqn_l1.5', 'ddqn_l1.5'), ('crddqn_l1@infer1.5', 'crddqn_l1.5'),
                                    ('crddqn_l1@infer1.5', 'ddqn_l1.5')],
                    col='J15', title='Weighted objective J(lambda = 1.5)')

    lam_sweep(avg, seeds)

    say('\n## 4. Failure-model sensitivity')
    for fm in sorted(avg.fail_model.unique()):
        fams = ['best_static', 'rule', 'ddqn', 'crddqn_l1']
        main_table(avg, seeds, fm, fams, f'Failure model: {fm}')
        compare_section(avg, fm, [('rule', 'best_static'), ('ddqn', 'best_static'), ('crddqn_l1', 'best_static'),
                                  ('crddqn_l1', 'ddqn')], title=f'{fm}: comparisons')

    seed_spread(raw, 'linear', ['dqn', 'ddqn', 'ddqn_per', 'ddqn_2h_l1', 'crddqn_l1', 'crddqn_l1.5', 'ddqn_l1.5'])
    open('results/exp_report.md', 'w').write('\n'.join(OUT) + '\n')
    print('\nwrote results/exp_report.md')


if __name__ == '__main__':
    main()
