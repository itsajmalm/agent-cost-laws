"""Apply the escalation rule  eta_{k+1} > eta_k  <=>  p_{k+1}/p_k > C_{k+1}/C_k  to pairs of runs.

Pairs: (a) SciCode zero-shot (L1) -> tool-calling / generalist (L2), same model and effort;
       (b) reasoning effort low -> default -> high, same benchmark, scaffold and model.
Writes results/escalation.csv.
"""
import os

import numpy as np
import pandas as pd

from .paths import RESULTS

EFFORT_ORDER = {'low': 0, 'default': 1, 'high': 2}
COLUMNS = ['kind', 'bench', 'model', 'frm', 'to', 'acc_from', 'acc_to', 'cost_from', 'cost_to',
           'p_ratio', 'c_ratio', 'tok_ratio', 'eta_up']


def _pair(kind, a, b):
    if pd.isna(a.accuracy) or pd.isna(b.accuracy):
        return None
    return dict(kind=kind, bench=a.bench, model=a.model,
                frm=f'{a.scaffold}/{a.effort}', to=f'{b.scaffold}/{b.effort}',
                acc_from=a.accuracy, acc_to=b.accuracy, cost_from=a.cost_per_task, cost_to=b.cost_per_task,
                p_ratio=b.accuracy / a.accuracy if a.accuracy > 0 else np.inf,
                c_ratio=b.cost_per_task / a.cost_per_task,
                tok_ratio=b.tokens_per_task / a.tokens_per_task,
                eta_up=(b.accuracy / b.cost_per_task) > (a.accuracy / a.cost_per_task))


def main():
    runs = pd.read_csv(os.path.join(RESULTS, 'runs.csv'), float_precision='round_trip')
    rows = []
    sc = runs[runs.bench == 'scicode']
    for _, a in sc[sc.scaffold == 'zero-shot'].iterrows():
        same = sc[(sc.scaffold != 'zero-shot') & (sc.model == a.model) & (sc.effort == a.effort)]
        rows += [_pair('scaffold', a, b) for _, b in same.iterrows()]
    for _, d in runs.groupby(['bench', 'scaffold', 'model']):
        d = d.assign(o=d.effort.map(EFFORT_ORDER)).sort_values('o')
        rows += [_pair('effort', d.iloc[i], d.iloc[i + 1]) for i in range(len(d) - 1)]
    esc = pd.DataFrame([r for r in rows if r], columns=COLUMNS)  # columns kept even with no pairs
    esc.to_csv(os.path.join(RESULTS, 'escalation.csv'), index=False, lineterminator='\n')
    return esc
