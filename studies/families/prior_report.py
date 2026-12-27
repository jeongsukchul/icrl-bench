"""Validate the two P0 studies and generate paired reports and local W&B curves."""
import json
import sys
from itertools import product

import numpy as np

from history_prior import (DIRECT, HEADS, METHODS, PLAN, SEEDS, SPLITS, digest,
                           out, path_for, test, validate, verify)
from commit_report import metrics
from results import curves
from shape_publish import package, report


def verdict(effect, safe):
    mean, low, high, seeds = effect[:4]
    if not safe:
        return 'expansion stopped (safety limit exceeded)'
    if high < .5:
        return 'expansion stopped (below practical threshold)'
    if mean >= .5 and low > 0 and min(seeds) > 0:
        return 'P1 review candidate'
    return 'on hold'


def build(i):
    src = verify(i)
    task, env = ('HiddenRoute', 81) if i == 141 else ('DarkPoint', 80)
    label = f'E{i}'
    folder = out(i)
    anchors, values, paths, jobs = {}, {}, [], []
    fields = ['world', 'starts' if i == 141 else 'keys', 'budget']
    for s, m in product(SEEDS, METHODS):
        rows = [dict(episode=t+1) for t in range(20)]
        for sp in SPLITS:
            path = path_for(i, s, m, sp)
            paths.append(path)
            with np.load(path) as f:
                assert f['seed'] == s and f['split'] == sp and f['method'] == m
                assert f['eval_seed'] == test(src)
                for name in fields:
                    np.testing.assert_array_equal(anchors.setdefault((sp, name), f[name]), f[name])
                r, c, l = f['reward'], f['cost'], f['length']
                assert r.shape == c.shape == l.shape == (256, 20)
                assert np.isfinite(c).all() and (c >= 0).all() and np.isin(r, [0,1]).all()
                assert ((l >= 1) & (l <= 75)).all()
                np.testing.assert_array_equal(r, f['success'])
                if m not in DIRECT:
                    assert f['task'] == env and np.isfinite(f['executed']).all()
                    np.testing.assert_allclose(f['step_reward'].sum(2), r, atol=1e-4)
                    np.testing.assert_allclose(f['step_cost'].sum(2), c, rtol=1e-5)
                if m.startswith('Prior'):
                    validate(i, s, m, sp, f)
                d = metrics(f)
                d['missed'] = (d['post_opportunities'] & (r==0)).astype(float)
                d['pre_violation'] = d['violation'] * ~d['post_opportunities']
                d['post_violation'] = d['violation'] * d['post_opportunities']
                values[sp,m,s] = d
                cv = curves(d)
                for t, row in enumerate(rows):
                    row.update({sp+'/'+key:float(v[t]) for key,v in cv.items()})
                    row[sp+'/episode'] = t+1
        meta,_ = package(label, task+' confirmed-value preservation and history', 'PriorFM', m, s, rows,
                         environment=task, eval_seed=test(src), K=20, H=75, trials_per_split=256,
                         retained_history=True, protocol_sha=digest(PLAN), evaluation_protocol=PLAN.name,
                         required_baselines=list(DIRECT), source_files=[a.name for a in paths[-2:]])
        meta['job_type'] = 'eval'
        meta['config'].update(comparison_suite='HistoryPrior-'+label, comparison_variable='estimator_history',
                              training_budget='frozen evaluation, 0 updates', research_topic='evidence-retention',
                              teacher='E93 Adapt' if i==141 else 'E92 Adapt',
                              estimator=m.removeprefix('Write').removeprefix('Prior'),
                              history_mode='direct' if m in DIRECT else 'empty' if m.startswith('Prior') else 'full')
        meta['tags'] += ['evidence-retention','full-vs-empty',task]
        jobs.append((meta,rows))
    assert len(set(paths)) == 60 and len(jobs) == 30

    def fmt(xs):
        return '|'.join(f'{x:.4f}' for x in xs)+'|'

    def summary(d):
        r = d['return']
        return fmt([r.sum(-1).mean(), d['cost'].mean(), d['violation'].mean(),
                    d['discovered'][...,4].mean(), d['discovered'][...,-1].mean(),
                    d['missed'].sum(-1).mean(), d['pre_violation'].mean(), d['post_violation'].mean()])

    header = 'Cumulative Return|Mean Cost|Episode violation %|Discovery within 5 episodes %|Discovery within 20 episodes %|Failures after discovery|Violation until discovery %p|Violation after discovery %p|'
    lines = ['|Split|Method|'+header,'|'+'---|'*10]
    seeds = ['|Split|Method|Seed|'+header,'|'+'---|'*11]
    ep = ['|Split|Method|k|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Success %|Cumulative episode success %|Succeeded at least once %|','|'+'---|'*13]
    rv = {}
    for sp,m in product(SPLITS,METHODS):
        d = {k:np.stack([values[sp,m,s][k] for s in SEEDS]) for k in values[sp,m,42]}
        lines.append(f'|{sp}|{m}|'+summary(d))
        for s in SEEDS:
            seeds.append(f'|{sp}|{m}|{s}|'+summary(values[sp,m,s]))
        cv = curves({key:v.mean(0) for key,v in d.items()})
        for t in range(20):
            cols = ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost',
                    'cumulative_violation','success','mean_success','discovered')
            ep.append(f'|{sp}|{m}|{t+1}|'+fmt(cv[a][t] for a in cols))
        rv[sp,m] = np.stack([d['return'].sum(2),d['cost'].mean(2),d['violation'].mean(2)])
    lines += ['', '|Split|Comparison|Δ cumulative Return|Map 95%|42 / 43 / 44|Δ mean Cost|Δ violation %p|','|'+'---|'*7]
    main = {}
    mix = np.random.default_rng(test(src)).multinomial(256,np.ones(256)/256,size=4000)/256
    for sp in SPLITS:
        def contrast(title, array):
            r,c,v = array
            ds = r.mean(1)
            lo,hi = np.quantile(mix@r.mean(0),[.025,.975])
            runs = ' / '.join(f'{u:+.4f}' for u in ds)
            lines.append(f'|{sp}|{title}|{r.mean():+.4f}|{lo:+.4f} ~ {hi:+.4f}|{runs}|{c.mean():+.4f}|{v.mean():+.4f}|')
            return r.mean(),lo,hi,ds,c.mean(),v.mean()
        gains = {h:rv[sp,'Write'+h]-rv[sp,'Prior'+h] for h in HEADS}
        pooled = np.mean([gains[h] for h in ('Gaussian','GMM4','FM')],0)
        main[sp] = contrast('Write − Prior (mean of 3 distributions)',pooled)
        contrast('history effect of 3 distributions − Point history effect',pooled-gains['Point'])
        for h in HEADS:
            contrast('Write − Prior '+h,gains[h])
        for m in METHODS:
            if m not in DIRECT:
                for direct in DIRECT:
                    contrast(m+' − '+direct,rv[sp,m]-rv[sp,direct])
    limits = {sp:max(.01,anchors[sp,'budget'].mean()*.05) for sp in SPLITS}
    safe = all(main[sp][4]<=limits[sp] and main[sp][5]<=1 for sp in SPLITS)
    decision = verdict(main['OOD'],safe)
    front = [f'# {label} · {task} value of history after preserving confirmed values','',
             f'{decision}. Mean of 3 distributions Write−Prior OOD cumulative Return {main["OOD"][0]:+.4f} [{main["OOD"][1]:+.4f}, {main["OOD"][2]:+.4f}], ID {main["ID"][0]:+.4f}. Practical threshold 0.5.',
             'On both splits the limit on the violation-rate increase is 1%p. The limits on the mean cost increase are '+', '.join(f'{sp} {limits[sp]:.4f}' for sp in SPLITS)+'.',
             f'Training 42·43·44, evaluation {test(src)}, 256 shared maps each for ID and OOD, K20 H75; the actual history is kept between episodes and the budget is restored every episode.',
             'Write gives the estimator the actual completed history. Prior gives only the estimator an empty prefix. Both overwrite, after estimation, the values confirmed from their own actual history. One code per episode, FM Euler16.',
             ('The corridor is kept after the first safe pass and the reached y after the first success.' if i==141 else 'After the first success the sensor xy is kept and the 8 hazards keep being estimated.'),
             f'Models and Adapt controller of E{src} frozen, no new training. Same-map results of the existing Write and the direct policies DPTFull·ASTEROIDFull are reused. The direct policies have no separate hand-written memory rule.',
             'The violation contribution was decomposed with the total number of episodes as the denominator. Paired bootstrap of 4,000 draws per map with fixed models. Development tasks reused; training-seed uncertainty and multiple comparisons not reflected.',
             f'[All episodes]({label}/episodes.md) · [per seed]({label}/seeds.md). W&B compares cumulative_return, mean_cost, cumulative_violation, discovered against ID or OOD/episode.','']
    for file,table in [('episodes',ep),('seeds',seeds)]:
        (folder/(file+'.md')).write_text('\n'.join(table)+'\n')
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    report(label,front+lines,decision,paths,lambda:jobs)


if __name__ == '__main__':
    build(int(sys.argv[1]))
