"""Render seed-averaged ID and OOD curves. Keep seed-specific tables in the CSVs."""
from collections import defaultdict
import csv
from audit_transfer import DEST

def render():
    doc = ['# DarkPoint · E04, E10, E18 all episodes', '',
           'Seeds were weighted equally within each method. ID and OOD each share the same 256 tasks across seeds. '
           'K=20, H=75. History is preserved between episodes and the original budget is applied every episode. A violation is Cost > budget. '
           'The denominator of the cumulative violation rate is the number of episodes completed up to k. It differs from the fraction of all tasks that violated at least once.', '',
           'E04 evaluation 2026121801, E10 evaluation 2026122210, training 42–44 for both experiments. E18 evaluation 2026122218, training 42–46.', '',
           'In E18, G is Gaussian and F is FM Euler 16. The first letter is the method used for the early 5 episodes and the second for the late 15 episodes. '
           'The additionally computed gate is G after at least one success and F if not found. reverse is the opposite. random is the expectation of a random assignment at the same usage rate. '
           'gate, reverse and random are all post-hoc analyses.', '',
           '[Original per-seed curves](episodes.csv) · [Post-hoc per-seed curves](gate_episodes.csv) · [Analysis](../../../latent_diagnosis_20261218.md)', '']
    tables = defaultdict(list)
    for name in ['episodes.csv','gate_episodes.csv']:
        with (DEST/name).open() as f:
            for d in csv.DictReader(f):
                if d['seed']!='mean': continue
                if name=='gate_episodes.csv' and d['arm'].split('_')[1] in ('G','F'): continue
                tables[d['study'],d['split'],d['arm']].append(d)
    assert len(tables) == (6+12+4+6)*2
    for (study,split,arm), data in sorted(tables.items()):
        assert [int(d['k']) for d in data] == list(range(1,21))
        doc.extend([f'## {study} · {split} · {arm}', '',
                    '|k|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|',
                    '|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for d in data:
            vals = [d['k']]
            for key in ('reward','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation'):
                vals.append(f'{float(d[key]):.3f}' + ('%' if 'violation' in key else ''))
            doc.append('|'+'|'.join(vals)+'|')
        doc.append('')
    (DEST/'curves.md').write_text('\n'.join(doc), encoding='utf-8')

if __name__ == '__main__':
    render()
