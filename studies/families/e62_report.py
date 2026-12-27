"""E62 Teacher codes versus archived E58 controls. No extra baseline jobs."""
import json

import numpy as np

from belief_specs import SEEDS, base, es, fits, methods, raw
from common import ROOT, SPLITS
from results import csvout, curves, outdir
from reuse_spec import sha
from shape_publish import report

EXP = 'E62'
REF = 'E58'
PRIMARY = ('FM8', 'E58 FM8')
SECONDARY = ('FM8', 'Gaussian8')


def contrast(delta):
    # Within-task contrasts, then training seeds, then resample order blocks.
    assert delta.shape == (3, 1536)
    blocks = delta.mean(0).reshape(32, 48).mean(1)
    rng = np.random.default_rng(es(EXP))
    lo, hi = np.quantile(rng.choice(blocks, (2000, 32)).mean(1), [.025, .975])
    wins = int((delta.mean(1) > 0).sum())
    effect = blocks.mean()
    passed = wins == 3 and effect >= 1.5 and lo > 0
    decision = 'passed' if passed else 'practical advantage rejected' if hi < 1.5 else 'inconclusive'
    return effect, lo, hi, wins, decision


def paired_results(metrics, sp, paths):
    previous = json.loads((outdir(REF)/'check.json').read_text())['sha256']
    with np.load(ROOT.parent/'alchemy_p9_1216/control.npz') as control:
        rewards = control['r']
    reference = None
    for exp in (REF, EXP):
        for method in methods(exp):
            results = []
            for seed in SEEDS:
                path = raw(exp, seed, method, sp)
                if exp == REF:
                    assert sha(path) == previous[path.name]
                else:
                    paths.append(path)
                values, world = metrics(exp, seed, method, sp)
                if reference is None:
                    reference = world
                for key in ('world', 'order'):
                    np.testing.assert_array_equal(world[key], reference[key])
                with np.load(path) as data:
                    actions = data['actions']
                    assert ((0 <= actions) & (actions < 6)).all()
                    r = rewards[world['world'][:,None],world['order'],actions]
                np.testing.assert_array_equal(r, values['return'])
                np.testing.assert_array_equal(r == 15, values['success'])
                results.append(values)
            name = method if exp == EXP else 'E58 ' + method
            yield name, {key: np.stack([v[key] for v in results]) for key in values}


def summarize_teacher(metrics, entries):
    d = outdir(EXP)
    lines = ['# E62 · Alchemy full-rule Teacher latent', '',
             'Estimates the per-seed standardized 32-dimensional code of E11 Full. E58 is the 9-dimensional raw-rule control. '
             'Each estimator has 2000 updates, and each Student 4000 behavior-cloning updates, batch 64. One sample and eight samples share the estimator. '
             'The eight samples are individual tokens. Exact8 draws 8 rules compatible with the public observations and shows them in the same space.',
             'Training seeds 42·43·44, evaluation 2026122458. 48 rules × 32 orders = 1536 tasks per split. '
             'K=10, H=2, the latest 10 transitions are kept across episodes. OOD presents the axis orders grouped. Cost, budget and violation rate are not defined.',
             'The E58 controls were recomputed from stored results. DPT and HT have no rule-estimation target. '
             'The dimension and scale of the target, the supervision and the number of related weights change. Even with the same random key the noise vector differs.',
             '[All episodes](E62/episodes.md) · [Per seed](E62/seeds.csv) · [Training](E62/validation.csv) · '
             '[Existing controls and W&B](E58.md) · [Design review](../checks/E62-design.md)']
    paths, seeds, verdicts, episodes = [], [], [], ['# E62 all episodes']
    for sp in SPLITS:
        lines += ['', f'## {sp}', '', '|Method|Cumulative Return|Mean success rate|42 / 43 / 44 Return|',
                  '|---|---:|---:|---|']
        totals = {}
        for name, values in paired_results(metrics, sp, paths):
            totals[name] = values['return'].sum(2)
            scores = ' / '.join(f'{v:.3f}' for v in totals[name].mean(1))
            mean = curves({k:v.mean(0) for k,v in values.items()})
            lines.append(f"|{name}|{totals[name].mean():.3f}|{mean['mean_success'][-1]:.2%}|{scores}|")
            episodes += ['',f'## {sp} · {name}','','|k|'+'|'.join(mean)+'|','|---|'+'---:|'*len(mean)]
            for i in range(10):
                episodes.append(f'|{i+1}|'+'|'.join(f'{v[i]:.5f}' for v in mean.values())+'|')
            for i,seed in enumerate(SEEDS):
                per_seed = curves({k:v[i] for k,v in values.items()})
                for t in range(10):
                    seeds.append(dict(split=sp,method=name,seed=seed,episode=t+1,
                                      **{k:float(v[t]) for k,v in per_seed.items()}))
        lines += ['', '|Cumulative Return difference|Mean|95% paired interval|Improved seeds|Verdict|', '|---|---:|---|---:|---|']
        passed = []
        pairs = [PRIMARY, SECONDARY, ('FM8','FM1'), ('FM8','E58 DPT'), ('FM8','Point')]
        pairs += [(m,'E58 '+m) for m in methods(EXP) if m!='FM8']
        for a,b in pairs + [('Change in FM8−Gaussian8 difference',None)]:
            delta = (totals[a]-totals[b] if b else
                     totals['FM8']-totals['Gaussian8']-totals['E58 FM8']+totals['E58 Gaussian8'])
            effect,lo,hi,wins,decision = contrast(delta)
            name = a+' − '+b if b else a
            if sp=='ID' and (a,b) in (PRIMARY, SECONDARY):
                passed.append(decision=='passed')
                verdicts.append(f'{name} {decision}')
            else:
                decision='auxiliary'
            lines.append(f'|{name}|{effect:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{wins}/3|{decision}|')
        if sp=='ID':
            eligible = all(passed) and totals['FM8'].mean() >= max(totals[m].mean() for m in ('FM1','E58 DPT'))
            verdicts.append('FM expansion can be reconsidered' if eligible else 'FM expansion condition not met')
    lines.insert(2, '**'+' · '.join(verdicts)+'**')
    lines += ['', 'The primary comparison is the target replacement for FM8. The passing criterion is ID +1.5 or more, improvement in all three seeds, and a positive interval lower bound. '
              'The 32 order blocks were resampled 2000 times. Training-seed uncertainty and multiple-comparison correction are not included.',
              'In local W&B, group by config.method the train/loss against train/updates for job_type=train, and for eval the '
              'cumulative_return against ID/episode and OOD/episode. The raw control is E58.']
    (d/'episodes.md').write_text('\n'.join(episodes)+'\n')
    csvout(d/'seeds.csv',seeds)
    rows = [dict(seed=s,method=m,**json.loads((base(EXP,s)/(m+'.json')).read_text())['logs'][-1])
            for s in SEEDS for m in fits(EXP)+methods(EXP)]
    fields = sorted(set().union(*rows))
    csvout(d/'validation.csv',[{k:row.get(k,'') for k in fields} for row in rows])
    assert len(paths)==36
    report(EXP, lines, verdicts, paths, lambda:entries(EXP))
