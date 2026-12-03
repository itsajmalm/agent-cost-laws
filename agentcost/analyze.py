"""Test the cost laws on agent trajectories.

Reads cache/rows/*.csv and cache/runs/*.json; writes results/*.csv and results/summary.json.
"""
import glob, json, math, os, re

import numpy as np
import pandas as pd

from .paths import ROWS, RUNS, RESULTS as OUT


def bench_of(run):
    for b in ('scicode', 'taubench_airline', 'swebench_verified_mini', 'assistantbench', 'corebench_hard', 'gaia'):
        if run.startswith(b):
            return b
    return run.split('_')[0]


def scaffold_of(run):
    r = run.lower()
    if 'zero_shot' in r:
        return 'zero-shot'
    if 'tool_calling' in r or 'toolcalling' in r:
        return 'tool-calling'
    if 'generalist' in r:
        return 'generalist'
    return 'other'


def core_model(name):
    s = (name or '').lower().split('/')[-1]
    s = re.sub(r'[^a-z0-9]', '', s)
    for k, v in [('claude37sonnet', 'claude-3.7-sonnet'), ('claude3', 'claude-3.7-sonnet'), ('claudeopus41', 'claude-opus-4.1'),
                 ('claudeopus4', 'claude-opus-4'), ('claudesonnet45', 'claude-sonnet-4.5'), ('claudesonnet4', 'claude-sonnet-4'),
                 ('claudehaiku45', 'claude-haiku-4.5'),
                 ('deepseekr1', 'deepseek-r1'), ('deepseekv3', 'deepseek-v3'), ('deepseekchat', 'deepseek-v3'), ('deepseekreasoner', 'deepseek-r1'),
                 ('gemini20flash', 'gemini-2.0-flash'), ('gpt41', 'gpt-4.1'), ('gpt4o', 'gpt-4o'), ('gpt5', 'gpt-5'),
                 ('o4mini', 'o4-mini'), ('o3mini', 'o3-mini'), ('o3', 'o3')]:
        if k in s:
            return v
    return s


def effort_of(run):
    r = run.lower()
    for e in ('high', 'low', 'medium', 'minimal'):
        if f'_{e}' in r:
            return e
    return 'default'


def load():
    metas = {}
    for p in sorted(glob.glob(os.path.join(RUNS, '*.json'))):
        m = json.load(open(p, encoding='utf8'))
        metas[m['run']] = m
    frames = []
    for run, m in metas.items():
        p = os.path.join(ROWS, run + '.csv')
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, dtype={'task_id': str}, float_precision='round_trip')
        if df.empty:
            continue
        cfg = m.get('config') or {}
        agent_model = (cfg.get('agent_args') or {}).get('model_name') or cfg.get('agent_name') or run
        df['run'] = run
        df['bench'] = bench_of(run)
        df['scaffold'] = scaffold_of(run)
        df['agent_core'] = core_model(agent_model) if core_model(agent_model) else core_model(run)
        if df['agent_core'].iloc[0] not in df['model'].map(core_model).unique():
            # fall back to the run name if the config model string is unusual
            df['agent_core'] = core_model(run)
        df['call_core'] = df['model'].map(core_model)
        frames.append(df)
    calls = pd.concat(frames, ignore_index=True)
    calls['started_at'] = pd.to_datetime(calls['started_at'], utc=True, format='mixed')
    return metas, calls


def agent_calls(calls):
    """Calls made by the agent's own model (excludes e.g. the tau-bench user simulator)."""
    a = calls[calls['call_core'] == calls['agent_core']].copy()
    a = a[a['task_id'].notna()]
    a = a.sort_values(['run', 'task_id', 'started_at'])
    a['t'] = a.groupby(['run', 'task_id']).cumcount() + 1
    return a


def per_task(a):
    g = a.groupby(['bench', 'scaffold', 'run', 'agent_core', 'task_id'])
    tasks = g.agg(T=('t', 'max'), I=('prompt', 'sum'), O=('completion', 'sum'),
                  R=('reasoning', 'sum'), C=('cache_read', 'sum'), P1=('prompt', 'first')).reset_index()
    return tasks


def fit_linear_growth(a, min_T=4):
    """Per trajectory, fit P_t = s + delta (t-1). Return per-task (s, delta, R2) and Eq.(2) fit quality."""
    rows = []
    for key, d in a.groupby(['bench', 'scaffold', 'run', 'task_id']):
        T = len(d)
        if T < min_T:
            continue
        t = d['t'].to_numpy(float) - 1
        P = d['prompt'].to_numpy(float)
        A = np.vstack([np.ones_like(t), t]).T
        (s, delta), *_ = np.linalg.lstsq(A, P, rcond=None)
        pred = A @ np.array([s, delta])
        ss_res = ((P - pred) ** 2).sum()
        ss_tot = ((P - P.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        I_obs = P.sum()
        I_eq2 = s * T + delta * T * (T - 1) / 2  # Eq. (2) with fitted s, delta
        rows.append(dict(bench=key[0], scaffold=key[1], run=key[2], task_id=key[3], T=T, s=s, delta=delta,
                         r2_step=r2, I_obs=I_obs, I_eq2=I_eq2, P_first=P[0], P_last=P[-1],
                         monotone_frac=float((np.diff(P) >= 0).mean())))
    return pd.DataFrame(rows)


def heldout_growth(a, min_T=6):
    """Fit (s, delta) on the first half of a trajectory; predict input tokens of the second half.
    Compare with a no-growth baseline that repeats the mean first-half prompt size."""
    rows = []
    for key, d in a.groupby(['bench', 'scaffold', 'run', 'task_id']):
        P = d['prompt'].to_numpy(float)
        T = len(P)
        if T < min_T:
            continue
        h = int(math.ceil(T / 2))
        t = np.arange(T, dtype=float)
        A = np.vstack([np.ones(h), t[:h]]).T
        (s, delta), *_ = np.linalg.lstsq(A, P[:h], rcond=None)
        pred_growth = (s + delta * t[h:]).sum()
        pred_flat = P[:h].mean() * (T - h)
        obs = P[h:].sum()
        rows.append(dict(bench=key[0], scaffold=key[1], run=key[2], task_id=key[3], T=T,
                         err_growth=abs(pred_growth - obs) / obs, err_flat=abs(pred_flat - obs) / obs,
                         bias_flat=(pred_flat - obs) / obs))
    return pd.DataFrame(rows)


def global_form(tasks):
    """Across trajectories: I ~ s*T + delta*T(T-1)/2 (Eq. 2) versus I ~ c*T (no growth)."""
    out = []
    for key, d in tasks[tasks['T'] >= 1].groupby(['bench', 'scaffold']):
        if len(d) < 10:
            continue
        T = d['T'].to_numpy(float); I = d['I'].to_numpy(float)
        X2 = np.vstack([T, T * (T - 1) / 2]).T
        b2, *_ = np.linalg.lstsq(X2, I, rcond=None)
        b1, *_ = np.linalg.lstsq(T[:, None], I, rcond=None)
        sst = ((I - I.mean()) ** 2).sum()
        r2_eq2 = 1 - ((I - X2 @ b2) ** 2).sum() / sst
        r2_lin = 1 - ((I - T * b1[0]) ** 2).sum() / sst
        out.append(dict(bench=key[0], scaffold=key[1], n=len(d), s_hat=b2[0], delta_hat=b2[1],
                        r2_eq2=r2_eq2, r2_linear=r2_lin))
    return pd.DataFrame(out)


def scaling_exponent(tasks):
    """Log-log slope of total input tokens vs steps, per benchmark/scaffold (T>=2)."""
    out = []
    for key, d in tasks[tasks['T'] >= 2].groupby(['bench', 'scaffold']):
        x, y = np.log(d['T']), np.log(d['I'])
        if len(d) < 10 or x.std() == 0:
            continue
        b, a0 = np.polyfit(x, y, 1)
        # bootstrap CI
        rng = np.random.default_rng(0)
        bs = []
        idx = np.arange(len(d))
        for _ in range(500):
            j = rng.choice(idx, len(idx))
            if x.iloc[j].std() > 0:
                bs.append(np.polyfit(x.iloc[j], y.iloc[j], 1)[0])
        out.append(dict(bench=key[0], scaffold=key[1], n_tasks=len(d), exponent=b,
                        ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                        median_T=d['T'].median(), p95_T=d['T'].quantile(0.95)))
    return pd.DataFrame(out)


def counterfactual(a, Ws=(4000, 8000, 16000), kappa=0.1):
    """Replay logged prompt sizes under bounded memory W and ideal append-only prefix caching."""
    rows = []
    for key, d in a.groupby(['bench', 'scaffold', 'run', 'task_id']):
        P = d['prompt'].to_numpy(float)
        s = P[0]
        base = P.sum()
        r = dict(bench=key[0], scaffold=key[1], run=key[2], task_id=key[3], T=len(P), I_obs=base)
        for W in Ws:
            r[f'I_W{W//1000}k'] = np.minimum(P, s + W).sum()
        # ideal append-only caching: tokens new at step t = P_t - P_{t-1} (>=0), first prompt fully new
        new = np.concatenate([[P[0]], np.clip(np.diff(P), 0, None)])
        new = np.minimum(new, P)
        r['I_cache_ideal'] = new.sum() + kappa * (base - new.sum())
        # observed provider caching (cost-weighted with same kappa)
        cr = d['cache_read'].to_numpy(float)
        r['I_cache_obs'] = (base - cr.sum()) + kappa * cr.sum()
        r['cache_read'] = cr.sum()
        r['new_tokens'] = new.sum()
        r['cache_read_frac'] = cr.sum() / base if base else np.nan
        r['ideal_cacheable_frac'] = 1 - new.sum() / base if base else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def run_table(metas, calls, a):
    rows = []
    for run, m in metas.items():
        d = calls[calls['run'] == run]
        da = a[a['run'] == run]
        if d.empty:
            continue
        acc = m.get('accuracy')
        cost = m.get('total_cost')
        n_tasks = len((m.get('successful_tasks') or [])) + len((m.get('failed_tasks') or []))
        rows.append(dict(run=run, bench=bench_of(run), scaffold=scaffold_of(run), model=d['agent_core'].iloc[0],
                         effort=effort_of(run), accuracy=acc, total_cost=cost, n_tasks=n_tasks or da['task_id'].nunique(),
                         agent_calls=len(da), all_calls=len(d),
                         in_tokens=da['prompt'].sum(), out_tokens=da['completion'].sum(),
                         reasoning_tokens=da['reasoning'].sum(), cache_read=da['cache_read'].sum(),
                         input_share=da['prompt'].sum() / max(1, da['prompt'].sum() + da['completion'].sum())))
    r = pd.DataFrame(rows)
    r['cost_per_task'] = r['total_cost'] / r['n_tasks'].replace(0, np.nan)
    r['eta'] = r['accuracy'] / r['cost_per_task']  # successes per dollar
    r['tokens_per_task'] = (r['in_tokens'] + r['out_tokens']) / r['n_tasks'].replace(0, np.nan)
    r['eta_tok'] = r['accuracy'] / (r['tokens_per_task'] / 1e6)  # successes per million tokens
    return r


def pareto(df, x='cost_per_task', y='accuracy'):
    d = df.sort_values([x, y], ascending=[True, False])
    best, flags = -1, []
    for _, r in d.iterrows():
        flags.append(r[y] > best)
        best = max(best, r[y])
    d = d.assign(pareto=flags)
    return d


def main(verbose=False):
    os.makedirs(OUT, exist_ok=True)
    metas, calls = load()
    a = agent_calls(calls)
    tasks = per_task(a)
    fits = fit_linear_growth(a)
    expo = scaling_exponent(tasks)
    cf = counterfactual(a)
    runs = run_table(metas, calls, a)
    ho = heldout_growth(a)
    gf = global_form(tasks)
    hos = ho.groupby(['bench', 'scaffold']).agg(n=('T', 'size'), med_err_growth=('err_growth', 'median'),
                                                med_err_flat=('err_flat', 'median'), med_bias_flat=('bias_flat', 'median')).reset_index()
    for name, df in [('tasks', tasks), ('fits', fits), ('exponents', expo), ('counterfactual', cf), ('runs', runs),
                     ('heldout', ho), ('heldout_summary', hos), ('global_form', gf)]:
        df.to_csv(os.path.join(OUT, name + '.csv'), index=False, lineterminator='\n')

    summ = {'n_runs': int(runs.shape[0]), 'n_trajectories': int(tasks.shape[0]),
            'n_agent_calls': int(a.shape[0]), 'n_all_calls': int(calls.shape[0]),
            'total_in_tokens': int(a['prompt'].sum()), 'total_out_tokens': int(a['completion'].sum())}
    # Eq.(2) fit quality per benchmark
    eq = []
    for key, d in fits.groupby(['bench', 'scaffold']):
        rel_err = (d['I_eq2'] - d['I_obs']).abs() / d['I_obs']
        r2_tot = 1 - ((d['I_obs'] - d['I_eq2']) ** 2).sum() / ((d['I_obs'] - d['I_obs'].mean()) ** 2).sum()
        eq.append(dict(bench=key[0], scaffold=key[1], n=len(d), median_T=d['T'].median(),
                       median_s=d['s'].median(), median_delta=d['delta'].median(),
                       median_r2_step=d['r2_step'].median(), r2_total=r2_tot,
                       median_rel_err=rel_err.median(), monotone=d['monotone_frac'].median(),
                       growth_ratio=(d['P_last'] / d['P_first']).median()))
    eq = pd.DataFrame(eq); eq.to_csv(os.path.join(OUT, 'eq2_fit.csv'), index=False, lineterminator='\n')
    # counterfactual savings per benchmark
    cs = []
    for key, d in cf.groupby(['bench', 'scaffold']):
        base = d['I_obs'].sum()
        row = dict(bench=key[0], scaffold=key[1], n=len(d), I_obs=base)
        for c in [c for c in d.columns if c.startswith('I_W') or c.startswith('I_cache')]:
            row['save_' + c[2:]] = 1 - d[c].sum() / base
        row['cache_read_frac'] = d['cache_read'].sum() / base
        row['ideal_cacheable_frac'] = 1 - d['new_tokens'].sum() / base
        cs.append(row)
    cs = pd.DataFrame(cs); cs.to_csv(os.path.join(OUT, 'counterfactual_summary.csv'), index=False, lineterminator='\n')
    summ['eq2'] = eq.to_dict('records'); summ['counterfactual'] = cs.to_dict('records')
    summ['exponents'] = expo.to_dict('records')
    summ['heldout'] = hos.to_dict('records'); summ['global_form'] = gf.to_dict('records')
    with open(os.path.join(OUT, 'summary.json'), 'w', newline='\n') as f:
        json.dump(summ, f, indent=1, default=float)
    if verbose:
        pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
        for df in (hos, gf, eq, expo, cs):
            print(df.round(3).to_string())
    return summ
