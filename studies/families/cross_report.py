"""Paired, source-stratified evaluation. The statistical unit is the world."""
import fcntl
import json
import subprocess
import time
import traceback
from itertools import product

import numpy as np

from cross_success import (A, BASE, DONORS, E, ES, H, K, METHODS, N, OLD, PLAN,
                           SEEDS, SPLITS, cell, digest, guard, modeldir, original,
                           out, prefix, FIELDS)
from results import ROOT, curves, note
from commit_report import metrics
from intervention_report import table, line, fmt
from shape_publish import package, report
from length_finish import pending, publish

D = out(E)
KEY = f'E{E}'
CASES = list(product(METHODS, METHODS, SEEDS))
TRIO = 'cumulative_return mean_cost cumulative_violation'
COLUMNS = 'Cumulative Return|Mean Cost|Episode violation %'


def read(d, m, s, sp):
    base = original(BASE, s, d, sp)
    if d == A:
        x = original(OLD, s, m, sp)
        tape = original(OLD, s, A, sp)
    else:
        with np.load(cell(s,d,m,sp)) as f:
            x = dict(f)
        assert x['protocol'] == digest(PLAN) and x['donor'] == d
        with np.load(cell(s,d,d,sp)) as f:
            tape = {'stamp': f['stamp']}
    assert x['seed'] == s and x['method'] == m and x['eval_seed'] == ES and x['split'] == sp
    for a in x.values():
        if a.dtype.kind in 'fc':
            assert np.isfinite(a).all()
    common = prefix(base['success'])
    for field in ('world','starts','budget'):
        np.testing.assert_array_equal(x[field], base[field])
    np.testing.assert_array_equal(x['stamp'], tape['stamp'])
    np.testing.assert_array_equal(x['common'], common)
    np.testing.assert_array_equal(prefix(x['success']), common)
    assert (x['budget']==0).all() and x['budget'].shape == (N,)
    assert ((x['length']>0)&(x['length']<=H)).all()
    assert np.isin(x['cost'], [0,1]).all()
    np.testing.assert_array_equal(x['reward'], x['success'])
    for k in FIELDS:
        assert x[k].shape == (N,K)
        keep = slice(None) if d == m else common
        np.testing.assert_array_equal(x[k][keep], base[k][keep])
    return metrics(x)


def record(d,m,s,values):
    rows = [dict(episode=i+1) for i in range(K)]
    for sp, a in values.items():
        for key, seq in curves(a).items():
            for row,v in zip(rows,seq):
                row[sp+'/'+key]=float(v)
        for i,row in enumerate(rows):
            row[sp+'/episode']=i+1
    name = d+'To'+m
    meta,_ = package(KEY,'HiddenRoute cross success',A,name,s,rows,donor=d,recipient=m,
                     environment='HiddenRoute',eval_seed=ES,trials_per_split=N,K=K,H=H,
                     retained_history=True,evaluation_protocol=PLAN.name,protocol_sha=digest(PLAN),
                     source_experiment='E203' if d==A else 'E189',heuristic='switch after first success')
    meta['job_type']='eval'
    meta['config'].update(comparison_suite='HiddenRoute Cross Success',comparison_variable='donor x recipient',
                          training_budget='frozen evaluation')
    meta['tags']+=['donor-crossover','heuristic-switch','paired-eval','frozen','HiddenRoute']
    if d==A:
        meta['tags'].append('reused-control')
    return meta,rows


def next_result(a):
    # Last axis contains success in percent, cost and violation in percent.
    valid = a['post_opportunities']
    rows = np.arange(len(valid))
    idx = valid.argmax(1)
    y = np.stack([a[k][rows,idx] for k in ('success','cost','violation')],-1)
    return np.where(valid.any(1)[:,None],y,np.nan)


def interact(first, other, weights):
    # shape [seed,world,3]. Keep the intersection, not the union of successes.
    x = first-other
    mask = np.isfinite(x[...,0])
    n = mask.sum(1)
    # Missing intersections cannot establish the equal-seed contrast.
    den = weights @ mask.T
    numerator = weights @ np.nan_to_num(x[...,0]).T
    draws = numerator / np.where(den,den,np.nan)
    return n, np.nansum(x,axis=1)/np.where(n,n,np.nan)[:,None], draws.mean(1)


def interval(samples):
    if not np.isfinite(samples).any():return np.array([np.nan,np.nan])
    return np.nanquantile(samples,[.025,.975])


def describe(v):
    lo,hi=interval(v)
    return f'[{lo:+.3f}, {hi:+.3f}]'


def interaction_report(sp, nxt, weights, rows):
    def gap(d,left,right):
        return nxt[d,left]-nxt[d,right]
    def aggregate(title,items):
        ns,levels,sims=zip(*items)
        sd=np.mean(levels,0)
        val=sd.mean(0)
        sim=np.mean(sims,0)
        counts=' / '.join(','.join(map(str,n)) for n in ns)
        rows.append(line([sp,title,counts,*[f'{z:+.4f}' for z in val],describe(sim),
                          ', '.join(f'{z:+.2f}' for z in sd[:,0]),np.isnan(sim).sum()]))
        return dict(mean=val,seed=sd,ci=interval(sim),small=any(n.sum()<30 or not n.all() for n in ns))
    items = []
    for d in DONORS:
        test=interact(gap(A,A,'FM'),gap(d,A,'FM'),weights)
        items.append(test)
        aggregate(f'A−FM gap · A collection−{d} collection',[test])
    main=aggregate('Primary contrast A−FM gap · A collection−other 5 equally weighted',items)
    aggregate('A−FM gap · A collection−neutral 4 equally weighted',items[:-1])
    for left in METHODS:
        parts=[interact(gap(left,left,r),gap(r,left,r),weights) for r in METHODS if r!=left]
        aggregate(left+' own-history interaction',parts)
    return main


def rule(results,has_cost=True):
    o=results['OOD']
    v=o['mean'][0]
    lo,hi=o['ci']
    safe=all(r['mean'][1]<=.01 and r['mean'][2]<=1 for r in results.values())
    if any(r['small'] for r in results.values()):
        status='on hold · insufficient intersection'
    elif v>=5 and lo>0 and o['seed'][:,0].min()>0 and results['ID']['mean'][0]>=-5:
        status='collector dependence supported candidate'
    elif hi<5:
        status='stop scaling at this size'
    else:
        status='on hold'
    detail=f'{v:+.3f}%p [{lo:+.3f}, {hi:+.3f}]' if np.isfinite(v) else 'cannot be computed'
    safety='no cost·budget' if not has_cost else 'relative safety verdict on hold' if any(r['small'] for r in results.values()) else 'relative safety limit '+('met' if safe else 'exceeded, safety advantage on hold')
    return f'{status} · difference of OOD next-episode success rate gaps {detail} · baseline +5%p · {safety}'


def build():
    cfg = guard()
    samples = np.random.default_rng(ES).integers(0,N,(4000,N))
    weights = np.stack([np.bincount(row,minlength=N) for row in samples]).astype(float)
    entries,paths=[],[]
    data={}
    for d,m,s in CASES:
        values={sp:read(d,m,s,sp) for sp in SPLITS}
        entries.append(record(d,m,s,values))
        for sp, value in values.items():
            paths.append(cell(s,d,m,sp))
            data[sp,d,m,s]=value
    assert len(paths)==len(set(paths))==cfg['expected_split_files']
    for s,m in product(SEEDS,METHODS):
        assert cfg['weights'][f'{s}/{m}']==digest(modeldir(BASE,s)/(m+'.msgpack'))
        for sp in SPLITS:
            ref=original(BASE,s,A,sp)
            x=original(BASE,s,m,sp)
            for key in ('starts','world','budget'):
                np.testing.assert_array_equal(x[key],ref[key])
    head='Split|Collection|Follow-up|'
    per=table(head+'Seed|'+COLUMNS+'|Branch count|Next success %|Next Cost|Next violation %')
    ep=table(head+'Episode|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative violation %|Success %|Discovery %')
    summary=table(head+COLUMNS+'|Discovery %|Branch count|Episodes after first success|Follow-up success %|Follow-up Cost|Follow-up violation %|Next success %|Next Cost|Next violation %')
    effects=table('Split|Contrast|Intersection count (42,43,44)|ΔΔ success %p|ΔΔ Cost|ΔΔ violation %p|Success rate difference 95% interval|By seed %p|Invalid resamples')
    contrast=table('Split|Collection|Follow-up comparison|Δ cumulative Return|Δ mean Cost|Δ violation %p|ΔR by seed|Task 95% interval|Δ next success %p|Δ next Cost|Δ next violation %p')
    matrices=[]
    results={}
    displays=('Overall cumulative Return / mean Cost / episode violation rate','Success rate / Cost / violation rate in the episode right after the first success','Success rate / Cost / violation rate over all episodes after the first success')
    def triplet(arr):
        return ' / '.join(f'{x:.3f}' for x in arr)
    def fields(arr):
        return [f'{x:.4f}' for x in arr]
    for sp in SPLITS:
        totals, nxt, rates={},{},{}
        for d,m in product(METHODS,repeat=2):
            group=[data[sp,d,m,s] for s in SEEDS]
            pack={k:np.concatenate([a[k] for a in group]) for k in group[0]}
            first=np.stack([next_result(a) for a in group])
            nxt[d,m]=first
            for s,a,y in zip(SEEDS,group,first):
                per.append(line([sp,d,m,s,*fmt(curves(a),TRIO),np.isfinite(y[:,0]).sum(),*fields(np.nanmean(y,0))]))
            v=curves(pack)
            for i in range(K):
                ep.append(line([sp,d,m,i+1,*fmt(v,'return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation success discovered',i)]))
            later=pack['post_opportunities']
            count=later.any(1).sum()
            assert count==np.isfinite(first[...,0]).sum() and count>0
            after=np.array([pack[key][later].mean() for key in ('success','cost','violation')])
            next_mean=np.nanmean(first,axis=(0,1))
            totals[d,m]=np.stack([pack['return'].sum(1),pack['cost'].mean(1),pack['violation'].mean(1)],-1).reshape(len(SEEDS),N,3)
            rates[d,m]=[totals[d,m].mean((0,1)),next_mean,after]
            summary.append(line([sp,d,m,*fmt(v,TRIO+' discovered'),count,later.sum(),*fields(after),*fields(next_mean)]))
        results[sp]=interaction_report(sp,nxt,weights,effects)
        for i,title in enumerate(displays):
            matrices+=['## '+sp+' · '+title,'']+table('Collection → follow-up|'+'|'.join(METHODS))
            for d in METHODS:
                matrices.append(line([d]+[triplet(rates[d,m][i]) for m in METHODS]))
            matrices.append('')
        for d,m,b in product(METHODS,repeat=3):
            if m==b:
                continue
            delta=totals[d,m]-totals[d,b]
            next_delta=np.nanmean(nxt[d,m]-nxt[d,b],axis=(0,1))
            samples_delta=weights@delta[...,0].mean(0)/N
            contrast.append(line([sp,d,m+'−'+b,*fields(delta.mean((0,1))),
                                  ', '.join(fields(delta[...,0].mean(1))),describe(samples_delta),*fields(next_delta)]))
    verdict=rule(results)
    info=['# E211 · HiddenRoute · Crossing first-success history collectors and follow-up policies','',verdict,'',
          '**[mixed · includes heuristic]** After the first success episode ends, the column policy takes over from the next episode. Only the common history is handed over, and afterwards each policy acts independently. **[heuristic · training only]** Expert labels that move toward the ground-truth corridor and goal were used. The estimators received additional corridor and goal supervision.',
          '', 'Rows are collectors, columns are follow-up policies. Overall scores retain undiscovered tasks. Next-episode and follow-up scores are computed only on tasks discovered within 19 episodes. The follow-up total is weighted by the number of episodes. The branch count is the total number of tasks over the three seeds.',
          '', 'E189 models frozen, 0 new training. The ASTEROID collection row is reused from E203. Seeds 42·43·44, evaluation 2026124189, 256 tasks each for ID·OOD, K20 H75, full history kept, budget 0 restored every episode. The same tasks are reused per seed, and ID and OOD are kept separate.',
          '', 'The primary contrast compares the next-episode success rate gap between follow-up ASTEROID (A) and FM when A collected versus when the other 5 collected. Only tasks on which both collectors of each pair succeeded within 19 episodes are kept, and collectors and seeds are equally averaged. Positive means the relative score of A is higher on A histories. Differences in branch time, path and history length remain. Neutral is the 4 excluding A and FM. The own-history interaction takes, for each policy, the follow-up gap against each other policy and averages the difference between the two collectors.',
          '', 'The 95% intervals were computed with 4,000 task-level paired resamples. They do not reflect training seed uncertainty or multiple comparisons. This is an exploratory diagnostic on existing development tasks.',
          '', '[Episodes 1~20](E211/episodes.md) · [By seed](E211/seeds.md) · [All paired contrasts](E211/contrasts.md) · [Interactions](E211/interactions.md) · [All numbers](E211/summary.md)',
          '', 'In W&B, filter by config.donor and then group by config.recipient. Compare cumulative_return, mean_cost and cumulative_violation per episode for ID and OOD.',
          ''] + effects + [''] + matrices
    for name,arr in [('episodes',ep),('seeds',per),('contrasts',contrast),('interactions',effects),('summary',summary)]:
        (D/(name+'.md')).write_text('\n'.join(arr)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,allow_nan=False))
    report(KEY,info,verdict,paths,lambda:entries)
    return entries


def watch():
    from finalize import finalize
    while not all(cell(s,d,m,sp).is_file() for d,m,s in CASES for sp in SPLITS):
        time.sleep(8)
    entries=build()
    text='Read only. No commands. Review registered design, results and limitations, in English.\n'
    text+=PLAN.read_text()+'\n'+(D/'draft.md').read_text()[:7200]
    try:
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],
                         input=text,text=True,capture_output=True,timeout=90)
        (ROOT/'checks/E211-review.err').write_text(r.stderr+('' if r.returncode==0 else r.stdout))
        if r.returncode==0:
            (ROOT/'checks/E211-review.md').write_text(r.stdout)
    except (OSError,subprocess.TimeoutExpired) as e:
        note('review unavailable',e)
    for _ in range(12):
        if not any(pending(e) for e in entries):
            break
        time.sleep(3)
    finalize(KEY,KEY)


if __name__=='__main__':
    with (ROOT/'logs/cross-watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch()
