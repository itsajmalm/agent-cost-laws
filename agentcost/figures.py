"""Export figure data as pgfplots coordinates (results/figure_data.tex), as used in the chapter's Fig. 2."""
import os

import pandas as pd

from . import analyze
from .paths import RESULTS

# (benchmark, scaffold) -> macro suffix
SERIES = {('taubench_airline', 'tool-calling'): 'tau', ('swebench_verified_mini', 'generalist'): 'swe',
          ('assistantbench', 'generalist'): 'web', ('scicode', 'tool-calling'): 'scitool',
          ('scicode', 'generalist'): 'scigen', ('scicode', 'zero-shot'): 'scizero'}
MAX_STEP, MIN_TRAJ = 30, 20


def main():
    _, calls = analyze.load()
    a = analyze.agent_calls(calls)
    runs = pd.read_csv(os.path.join(RESULTS, 'runs.csv'), float_precision='round_trip')
    lines = []
    # (a) median prompt size (k tokens) by step, steps reached by >= MIN_TRAJ trajectories
    for (b, s), nm in SERIES.items():
        d = a[(a['bench'] == b) & (a['scaffold'] == s) & (a['t'] <= MAX_STEP)]
        if d.empty:
            continue
        g = d.groupby('t')['prompt']
        n, med = g.size(), g.median() / 1000
        coords = ' '.join(f'({t},{med[t]:.2f})' for t in n[n >= MIN_TRAJ].index)
        lines.append(f'% {b}/{s}: median prompt (k tokens) by step\n\\def\\data{nm}{{{coords}}}')
    # (b) accuracy (%) vs cost per task (USD), one point per run
    pts = runs.dropna(subset=['accuracy', 'cost_per_task'])
    for (b, s), d in pts.groupby(['bench', 'scaffold']):
        coords = ' '.join(f'({r.cost_per_task:.4f},{100 * r.accuracy:.1f})' for r in d.itertuples())
        models = ', '.join(f'{m}/{e}' for m, e in zip(d.model, d.effort))
        name = b.replace('_', '') + s.replace('-', '')
        lines.append(f'% {b}/{s}: (cost per task USD, accuracy %)\n% models: {models}\n\\def\\pts{name}{{{coords}}}')
    with open(os.path.join(RESULTS, 'figure_data.tex'), 'w', encoding='utf8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    return len(lines)
