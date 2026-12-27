"""Checked local W&B streaming and per-task reports for the matched crossover."""
import fcntl
import json
import subprocess
import time
import traceback
from itertools import product

import numpy as np

import cross_recheck as spec
from cross_recheck import (A, BASES, METHODS, ROOT, SPLITS, cell, digest, guard,
                           label, models, reference, out)
from cross_report import describe, interaction_report, rule
from cross_success import prefix
from commit_report import metrics
from intervention_report import line, table, fmt
from results import curves, note
from length_finish import pending, publish
from shape_publish import package, report

TRIO='cumulative_return mean_cost cumulative_violation'
COL='Cumulative Return|Mean Cost|Episode violation %'
WORLD=('world','starts','keys','slip','source','pots','stones','budget')


def read(i,s,d,m,sp,anchors):
    e=BASES[i]
    _,n,k,h=spec.task(i)
    path=cell(i,s,d,m,sp)
    with np.load(path) as f:
        x={key:f[key] for key in f.files if key!='actions'}
    assert x['seed']==s and x['method']==m and x['donor']==d and x['split']==sp
    assert x['protocol']==digest(spec.plan(i)) and x['eval_seed']==spec.evaluation(i)
    base=reference(i,s,d,sp)
    if i in (223,226) and d==m:
        bank=spec.bank(i,sp)
        for key in ('world','starts','slip'):
            np.testing.assert_array_equal(bank[key],x[key])
    for key in WORLD:
        if key in base:
            np.testing.assert_array_equal(x[key],base[key])
            np.testing.assert_array_equal(anchors.setdefault((sp,key),x[key]),x[key])
    common=prefix(base['success'])
    np.testing.assert_array_equal(x['common'],common)
    np.testing.assert_array_equal(prefix(x['success']),common)
    assert x['stamp'].shape==(n,)
    np.testing.assert_array_equal(anchors.setdefault((sp,d,s),x['stamp']),x['stamp'])
    for key in ('reward','length','success','cost','progress','step_reward','action'):
        if key in base:
            val=x[key]
            assert val.shape[:2]==(n,k) and np.isfinite(val).all()
            mask=slice(None) if d==m else common
            np.testing.assert_array_equal(val[mask],base[key][mask])
    assert ((x['length']>0)&(x['length']<=h)).all()
    if e in (177,195,209):
        np.testing.assert_array_equal(x['success'],(x['step_reward']==15).any(2))
        np.testing.assert_array_equal(x['reward'],x['step_reward'].sum(2))
        assert (x['potions']<=12).all() and (x['submissions']<=3).all()
    elif e in (180,181,185):
        np.testing.assert_array_equal(x['success'],x['progress']==(3 if e==181 else 2))
    elif e!=193:
        np.testing.assert_array_equal(x['success'],x['reward']>0)
    assert ('budget' in x)==(e in (178,179))
    return metrics(x)


def entry(i,s,d,m,data):
    e=BASES[i]
    task,n,k,h=spec.task(i)
    rows=[{'episode':a+1} for a in range(k)]
    for sp,v in data.items():
        for a,row in enumerate(rows):
            row[sp+'/episode']=a+1
        for key,seq in curves(v).items():
            for row,value in zip(rows,seq):
                row[sp+'/'+key]=float(value)
    tag=d+'To'+m
    meta,_=package(f'E{i}',label(i),A,tag,s,rows,donor=d,recipient=m,environment=task,
                   eval_seed=spec.evaluation(i),trials_per_split=n,K=k,H=h,retained_history=True,
                   evaluation_protocol=spec.plan(i).name,protocol_sha=digest(spec.plan(i)),source_experiment=f'E{spec.source(i,m)}',
                   heuristic='switch after first success',expert=spec.expert(i))
    meta['job_type']='eval'
    meta['config'].update(comparison_suite=label(i),comparison_variable='donor x recipient',training_budget='frozen')
    meta['tags']+=['paired-eval','donor-crossover','heuristic-switch','frozen']
    if i in spec.NEW:
        meta['config']['donor_source']=f'E{spec.source(i,d)}'
    if i==226 and {d,m}<={'DPT',A}:meta['tags'].append('E223-reuse')
    if i==224 and {d,m}<={'DPT',A}:meta['tags'].append('E212-reuse')
    if e==178 and d==A and 'reused' in np.load(cell(i,s,d,m,'ID')).files:
        meta['tags'].append('E202-reuse')
    return meta,rows


def avg(x,axis=0):
    valid=np.isfinite(x).sum(axis)
    return np.nansum(x,axis=axis)/np.where(valid,valid,np.nan)


def fields(v):
    return [f'{x:.4f}' if np.isfinite(x) else '—' for x in v]


def bundle(a):
    r=a['return']
    missing=np.full(r.shape,np.nan)
    observations=np.stack([a['success'],a.get('cost',missing),a.get('violation',missing),r],-1)
    valid=a['post_opportunities']
    first=observations[np.arange(len(valid)),valid.argmax(1)]
    first[~valid.any(1)]=np.nan
    overall=np.stack([r.sum(1),observations[...,1].mean(1),observations[...,2].mean(1)],-1)
    return overall,first,observations[valid]


def build(i):
    runs=spec.seeds(i)
    cfg=guard(i)
    e=BASES[i]
    root=out(i)
    _,n,k,h=spec.task(i)
    safe=e in (178,179)
    assert models(i)==json.loads((root/'weights.json').read_text())
    weights=np.stack([np.bincount(row,minlength=n) for row in np.random.default_rng(cfg['eval_seed']).integers(0,n,(4000,n))]).astype(float)
    per=table('Split|Collection|Follow-up|Seed|'+COL+'|Branches|Next success %|Next Cost|Next violation %|Next Return')
    episodes=table('Split|Collection|Follow-up|Episode|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative violation %|Success %|Discovery %')
    summary=table('Split|Collection|Follow-up|'+COL+'|Discovery %|Branches|Follow-up episodes|Follow-up success %|Follow-up Cost|Follow-up violation %|Follow-up Return|Next success %|Next Cost|Next violation %|Next Return')
    effects=table(f'Split|Contrast|Intersection count {runs}|ΔΔ Success %p|ΔΔ Cost|ΔΔ Violation %p|Task 95% interval|Per seed %p|Invalid resamples')
    pairs=table('Split|Collection|Follow-up comparison|Δ Cumulative Return|Δ Mean Cost|Δ Violation %p|Per-seed ΔR|Task 95% interval|Δ Next success %p|Δ Next Cost|Δ Next violation %p|Δ Next Return')
    meta=[];paths=[];anchors={};matrices=[];results={}
    data={}
    for d,m,s in spec.cases(i):
        v={sp:read(i,s,d,m,sp,anchors) for sp in SPLITS}
        meta.append(entry(i,s,d,m,v))
        for sp,a in v.items():
            paths.append(cell(i,s,d,m,sp))
            data[sp,d,m,s]=a
    assert len(paths)==len(set(paths))==cfg['expected_split_files']
    for sp in SPLITS:
        nxt={};totals={};display={}
        for d,m in product(METHODS,repeat=2):
            group=[data[sp,d,m,s] for s in runs]
            merged={key:np.concatenate([a[key] for a in group]) for key in group[0]}
            v=curves(merged)
            total,first,later=bundle(merged)
            first=first.reshape(len(runs),n,4)
            nxt[d,m]=first
            totals[d,m]=total.reshape(len(runs),n,3)
            for s,y,a in zip(runs,first,group):
                per.append(line([sp,d,m,s,*fmt(curves(a),TRIO),np.isfinite(y[:,0]).sum(),*fields(avg(y))]))
            for t in range(k):
                episodes.append(line([sp,d,m,t+1,*fmt(v,'return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation success discovered',t)]))
            count=np.isfinite(first[...,0]).sum()
            follow=avg(first,(0,1))
            summary.append(line([sp,d,m,*fmt(v,TRIO+' discovered'),count,len(later),*fields(avg(later)),*fields(follow)]))
            display[d,m]=[fmt(v,TRIO),fields(follow[:3]),fields(avg(later)[:3])]
        for index,title in enumerate(('Overall cumulative Return / mean Cost / episode violation rate','Next-episode success rate / Cost / violation rate','Overall follow-up success rate / Cost / violation rate')):
            matrices+=['## '+sp+' · '+title,'']+table('Collection → follow-up|'+'|'.join(METHODS))
            for d in METHODS:
                matrices.append(line([d]+[' / '.join(display[d,m][index]) for m in METHODS]))
            matrices.append('')
        for d,m,b in product(METHODS,repeat=3):
            if m==b:continue
            delta=totals[d,m]-totals[d,b]
            sims=weights@delta[...,0].mean(0)/n
            pairs.append(line([sp,d,m+'−'+b,*fields(delta.mean((0,1))),', '.join(fields(delta[...,0].mean(1))),
                               describe(sims),*fields(avg(nxt[d,m]-nxt[d,b],(0,1)))]))
        if i==226:
            matrices += ['## '+sp+' · E226−E223 same-map diagonal comparison (no cost or budget)','']+table('Method|Cumulative Return|Existing|Difference|Per-seed difference|Task 95% interval')
            for m in METHODS:
                old=[]
                for seed in spec.seeds(i):
                    loc=cell(223,seed,m,m,sp)
                    assert digest(loc)==json.loads((out(223)/'check.json').read_text())['sha256'][loc.name]
                    with np.load(loc) as base:
                        np.testing.assert_array_equal(base['world'],spec.bank(i,sp)['world'])
                        old.append(base['reward'].sum(1))
                new=totals[m,m][...,0]
                diff=new-np.array(old)
                matrices.append(line([m,*fields([new.mean(),np.mean(old),diff.mean()]),', '.join(fields(diff.mean(1))),describe(weights@diff.mean(0)/n)]))
            matrices.append('')
        segment=[]
        res=interaction_report(sp,{k:v[:,:,:3] for k,v in nxt.items()},weights,segment)
        for row in segment:
            parts=row.split('|')
            if not safe:parts[5:7]=['—','—']
            effects.append('|'.join(parts).replace('+nan','—').replace('nan','—'))
        results[sp]=res
    verdict=rule(results,safe)
    info=[f'# E{i} · {label(i)}','',verdict,'',
          '**[mixed · includes heuristic]** [heuristic] When the first successful episode ends, switch from the row collection policy to the column follow-up policy. '+spec.expert(i),
          '',f'E{e} models frozen, 0 additional training. Training seeds {runs}, evaluation {cfg["eval_seed"]}, ID and OOD each {n} tasks, K{k} H{h}. Full history retained across episodes. '+('Budget restored every episode.' if safe else 'No cost or violation budget.'),
          '', 'Overall aggregates include undiscovered tasks. Follow-up aggregates are limited to tasks discovered by episode K−1. The next episode counts once per branch; the overall follow-up is weighted by the number of remaining episodes. The branch count is the total over three seeds. — is a value that is undefined or has no samples.',
          '', 'The primary contrast compares the next-success-rate gap of follow-up ASTEROID(A)−FM between A collection and the other five collectors. Only tasks discovered by both collectors are paired, with equal weight over seeds and collectors. A positive value means A scores relatively higher under A collection. If the intersection has 0 cases for a seed or fewer than 30 cases in total for a pair, that comparison is put on hold. With 0 cases for a seed the uniform mean is not computed. The four neutral ones are the collectors other than A and FM.',
          '', spec.NOTES.get(i,'Development maps reused.')+' Time point and path, collection distribution and additional ground-truth supervision differ. The task 95% interval uses 4,000 paired-task resamples and does not reflect seed variation or multiple comparisons.',
          '',f'[All episodes](E{i}/episodes.md) · [Per seed](E{i}/seeds.md) · [Paired contrasts](E{i}/contrasts.md) · [Interactions](E{i}/interactions.md) · [All numbers](E{i}/summary.md)',
          '', 'In W&B, use the config.donor filter and config.recipient groups. Compare per-split episode, cumulative_return and, where costs exist, mean_cost and cumulative_violation.','']
    for name,arr in [('episodes',episodes),('seeds',per),('contrasts',pairs),('interactions',effects),('summary',summary)]:
        (root/(name+'.md')).write_text('\n'.join(arr)+'\n')
    (root/'entries.json').write_text(json.dumps(meta,allow_nan=False))
    report(f'E{i}',info+effects+['']+matrices,verdict,paths,lambda:meta)
    return meta


def finish(i):
    from finalize import finalize
    entries=build(i)
    path=out(i)
    text='Read only. No commands. Critique the interpretation, safety and registered controls in English.\n'
    text+=spec.plan(i).read_text()+'\n'+(path/'draft.md').read_text()[:7700]
    try:
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],
                         input=text,capture_output=True,text=True,timeout=100)
        (ROOT/f'checks/E{i}-review.err').write_text(r.stderr+('' if r.returncode==0 else r.stdout))
        if r.returncode==0:
            (ROOT/f'checks/E{i}-review.md').write_text(r.stdout)
    except (OSError,subprocess.TimeoutExpired) as exc:
        note('review unavailable',i,exc)
    for _ in range(9):
        if not any(pending(x) for x in entries):break
        time.sleep(4)
    finalize(f'E{i}',f'E{i}')


def watch(stream,studies):
    done=set()
    anchors={i:{} for i in studies}
    while True:
        outstanding=False
        batch=[]
        for i in studies:
            if not stream and (ROOT/f'reports/E{i}.md').is_file():continue
            try:
                for d,m,s in spec.cases(i):
                    if (i,d,m,s) in done:continue
                    if not all(cell(i,s,d,m,sp).is_file() for sp in SPLITS):continue
                    if stream:
                        values={sp:read(i,s,d,m,sp,anchors[i]) for sp in SPLITS}
                        job=entry(i,s,d,m,values)
                        if pending(job):
                            batch.append(job)
                            continue
                    done.add((i,d,m,s))
                if all((i,d,m,s) in done for d,m,s in spec.cases(i)):
                    if not stream:finish(i)
                else:outstanding=True
            except Exception:
                outstanding=True
                traceback.print_exc()
        if not outstanding:return
        if batch:
            try:publish(batch)
            except Exception:
                traceback.print_exc()
                time.sleep(30)
        else:time.sleep(12)


if __name__=='__main__':
    import sys
    stream='--stream' in sys.argv
    follow='--recheck' in sys.argv
    studies=[224,225,223] if follow else spec.old.BASES
    name='recheck' if follow else 'suite'
    if '--lake226' in sys.argv:studies,name=[226],'lake226'
    with (ROOT/'logs'/(name+('-stream.lock' if stream else '-report.lock'))).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch(stream,studies)
