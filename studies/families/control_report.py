"""Validate paired campaign arrays and publish per-seed curves to local W&B."""
import json
import sys
from functools import lru_cache
import numpy as np
from control_spec import *
from prefix_report import load as original
from shape_publish import package, report
from results import curves, csvout
from commit_report import metrics


@lru_cache(maxsize=160)
def load(i,s,m,sp):
    e=SOURCE[i]
    f=path(i,s,m,sp)
    _,n,k,h,*_=TASKS[e]
    if m in OLD or (i==101 and m=='FMStudent'):
        assert digest(f)==json.loads((out(e)/'check.json').read_text())['sha256'][f.name]
        d=original(e,s,'FM1Full' if m=='FMStudent' else m,sp)
    else:
        with np.load(f) as obj:
            d=dict(obj)
        assert (int(d['seed']),str(d['method']),str(d['split']),int(d['eval_seed']))==(s,m,sp,eval_seed(e))
        assert str(d['protocol'])==digest(SPEC)
    assert d['reward'].shape==d['success'].shape==d['length'].shape==(n,k)
    assert np.isin(d['success'],[0,1]).all()
    assert ((d['length']>=1)&(d['length']<=h)).all()
    assert all(np.isfinite(v).all() for v in d.values() if v.dtype.kind in 'fc')
    if e in (80,81):
        assert d['cost'].shape==(n,k) and d['budget'].shape==(n,) and (d['cost']>=0).all()
    if e==82:
        np.testing.assert_allclose(d['reward'],d['success']*(1-.9*d['length']/h),atol=2e-6)
    ref=original(e,s,'DPTFull',sp)
    for col in ('world','keys','starts','order','budget'):
        assert (col in d)==(col in ref)
        if col in ref:
            np.testing.assert_array_equal(d[col],ref[col])
            if s!=42:
                np.testing.assert_array_equal(d[col],original(e,42,'DPTFull',sp)[col])
    return d


def training(i,s,name):
    f=modeldir(i,s)/(name+'.json')
    data=json.loads(f.read_text())
    assert data['protocol']==digest(SPEC) and data['sha']==digest(f.with_suffix('.msgpack'))
    assert data['seed']==s and len(data['rows'])==40 and data['rows'][-1]['train/updates']==4000
    assert (data['rows'][-1]['train/student_steps']>0)==(name=='Adapt')
    return data


def jobs(i,partial=False):
    e=SOURCE[i]
    title,n,k,h,*_=TASKS[e]
    exp=f'E{i}'
    def wrapped(s,m,kind,rows):
        reused=m in OLD or (i==101 and m=='FMStudent')
        meta,_=package(exp,title+' goal control','FMStudent',m,s,rows,
            eval_seed=eval_seed(e),K=k,H=2 if e==90 else h,trials_per_split=n,retained_history=True,
            required_baselines=['DPT','ASTEROID'],environment=title,context_length=k*h,
            protocol_sha=digest(SPEC),addendum_sha=digest(CHECKS),evaluation_protocol=SPEC.name,
            source=f'E{e} Full' if reused else exp,privileged=m.startswith('Truth') or m=='Expert',
            estimator='FM' if 'FM' in m else 'Gaussian' if 'Gaussian' in m else 'Point' if 'Point' in m else 'none')
        meta.update(job_type=kind)
        if kind=='train':meta['id']+='train'
        meta['tags']+=['goal-control','compare-fm-gaussian']
        meta['config'].update(comparison_suite='Control-'+exp,comparison_variable='controller_estimator',
          training_budget=f'E{e} Full checkpoint reuse' if reused else 'shared 2000 + 2000, batch 64, frozen Full estimators',
          updates=rows[-1].get('train/updates',0))
        return meta,rows
    for s in SEEDS:
        for name in ('BC','Adapt'):
            if partial and not (modeldir(i,s)/(name+'.json')).exists():continue
            yield wrapped(s,name,'train',training(i,s,name)['rows'])
        for m in methods(i):
            if partial and not all(path(i,s,m,sp).exists() for sp in SPLITS):continue
            rows=[{} for _ in range(k)]
            for sp in SPLITS:
                v=curves(metrics(load(i,s,m,sp)))
                for t,row in enumerate(rows):
                    row[sp+'/episode']=t+1
                    row.update({sp+'/'+a:float(b[t]) for a,b in v.items()})
            yield wrapped(s,m,'eval',rows)


def upload(i):
    from e40_stream import main
    def missing():
        for meta,rows in jobs(i,True):
            if not (ROOT/'reports/wandb'/(meta['id']+'.json')).exists():
                yield meta,rows
    main(missing)


def contrast(i, scores, a, b, draws):
    rows=[]
    for sp in SPLITS:
        for key, values in scores[sp,a].items():
            delta=values-scores[sp,b][key]
            avg=delta.mean(0)
            lo,hi=np.percentile(avg[draws].mean(1),[2.5,97.5])
            rows.append(dict(split=sp,method=a,reference=b,metric=key,delta=avg.mean(),
                             lower=lo,upper=hi,wins=int((delta.mean(1)>0).sum()),
                             **{f's{s}':v for s,v in zip(SEEDS,delta.mean(1))}))
    return rows


def decision(rows, threshold):
    d={(row['split'],row['metric']):row for row in rows}
    r=d['OOD','return']
    if any(row['delta']>bound for (_,metric),row in d.items()
           for field,bound in [('cost',.5),('violation',1.)] if metric==field):
        return 'safety hold'
    if r['upper']<threshold or d['ID','return']['delta'] < -threshold:
        return 'practically rejected'
    if (r['delta']>=threshold and r['wins']>=2 and r['lower']>0 and
        d['OOD','success']['delta']>=0):
        return 'follow-up candidate'
    return 'on hold'


def train_table(i):
    log=['# Shared controller training amount','',
         'The two branches share the first 2,000 updates and the demonstrations. Time is the cumulative elapsed time from the start of collection to the save of each branch. Adapt also includes the BC completion time.',
         f'[Training amount of existing policies and estimators](../E{SOURCE[i]}/training.md)','',
         '|Seed|Method|Task rows|Parameters|Updates|Demonstration transitions|Additional transitions|Cumulative seconds|Final loss|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in SEEDS:
        bc=training(i,s,'BC')
        for name in ('BC','Adapt'):
            d=training(i,s,name)
            assert d['tasks']==bc['tasks'] and d['rows'][:20]==bc['rows'][:20]
            row=d['rows'][-1]
            assert all(np.isfinite(list(r.values())).all() for r in d['rows'])
            log.append(f"|{s}|{name}|{len(d['tasks'])}|{d['parameters']}|4000|{row['train/expert_steps']}|{row['train/student_steps']}|{d['elapsed']:.2f}|{row['train/loss']:.6g}|")
    return log


def episode_tables(i,k,lines,methods,path,load):
    table=[]
    episodes=lines[:4]+['','|Split|Seed|Method|k|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Success %|Mean success %|Discovery %|',
                          '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    fields='return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation success mean_success discovered'.split()
    scores={}
    paths=set()

    def cell(c,t,names):
        return '|'.join(f'{c[name][t]:.4f}' if name in c else '—' for name in names)

    for sp in SPLITS:
        table+=['',f'## {sp}','','|Method|Cumulative Return|Mean Cost|Episode violation %|Mean success %|Discovery %|Success % after first success|','|---|---:|---:|---:|---:|---:|---:|']
        for m in methods:
            by={}
            for s in SEEDS:
                paths.add(path(i,s,m,sp))
                by[s]=metrics(load(i,s,m,sp))
            scores[sp,m]={name:np.stack([v[name].sum(1) if name=='return' else v[name].mean(1)
                                        for v in by.values()]) for name in ('return','cost','violation','success') if name in by[42]}
            by['All']={key:np.concatenate([v[key] for v in by.values()]) for key in by[42]}
            for s,v in by.items():
                c=curves(v)
                for t in range(k):
                    episodes.append(f'|{sp}|{s}|{m}|{t+1}|'+cell(c,t,fields)+'|')
            later=v['post_opportunities'].sum()
            post=f"{100*v['post_successes'].sum()/later:.3f}" if later else '—'
            table.append(f'|{m}|'+cell(c,-1,('cumulative_return','mean_cost','cumulative_violation','mean_success','discovered'))+f'|{post}|')

    return table,episodes,scores,paths


def build(i):
    guard(i)
    e=SOURCE[i]
    title,n,k,h,*_,threshold=TASKS[e]
    d=out(i)
    exp=f'E{i}'
    lines=[f'# {exp} · {title} conditional controller transfer','',
           f'Training 42·43·44, evaluation {eval_seed(e)}, {n} tasks each for ID and OOD, K={k}, H={2 if e==90 else h}. Valid history kept between episodes.',
           'Mean Cost and episode violation rate were computed with the budget restored every episode.' if e in (80,81) else 'This task has no Cost or violation budget.',
           f'[All episodes and seeds](%s/episodes.md) · [Paired differences and intervals](%s/paired.csv) · [Training amount](%s/training.md) · [Existing comparison](E{e}.md) · [Supplement](%s/checks.md) · [Design review](../checks/E92-101-design.md)' % ((exp,)*4)]
    if e==90: lines.append('Each episode auto-submits after one decision, so FMStudent equals FM1Full. OOD differs in the order in which the rules are presented.')
    table,episodes,scores,paths=episode_tables(i,k,lines,methods(i),path,load)
    comparisons=[('BCFM','FMStudent'),('AdaptFM','BCFM')]
    pairs=comparisons+[(a,b) for a in NEW+('FMStudent',) for b in ('DPTFull','ASTEROIDFull','FM1Full')]
    pairs+=[(c+'FM',c+m) for c in ('BC','Adapt') for m in ('Point','Gaussian')]
    pairs+=[('Adapt'+m,'BC'+m) for m in ('Point','Gaussian')]
    draws=np.random.default_rng(eval_seed(e)).integers(n,size=(2000,n))
    records=[]
    for a,b in pairs:
        rows=contrast(i,scores,a,b,draws)
        records+=rows
        if (a,b) not in comparisons:continue
        result=decision(rows,threshold)
        if (a,b)==comparisons[0]:verdict=result
        label='Original verdict' if (a,b)==comparisons[0] else 'Secondary verdict'
        r=next(v for v in rows if v['split']=='OOD' and v['metric']=='return')
        lines+=['',f"**{label} {result}** · {a} − {b} · OOD Δcumulative Return {r['delta']:+.4f} [95% {r['lower']:+.4f}, {r['upper']:+.4f}], positive {r['wins']}/3, threshold {threshold}.",
                'ΔReturn by seed '+', '.join(f"{s} {r[f's{s}']:+.4f}" for s in SEEDS)+'.']
        for sp in SPLITS:
            lines.append('- '+sp+' '+' · '.join(f"Δ{v['metric']} {v['delta']:+.4f}" for v in rows if v['split']==sp))
    lines+=['','After averaging over seeds, the same evaluation tasks were paired and resampled 2,000 times. Success and violation differences are in %p. These are development-task results that do not reflect seed uncertainty or multiple comparisons.',
            'DPTFull and ASTEROIDFull output actions directly from the history. The existing Full rows reuse the checked arrays. FMStudent fixes one FM sample per episode into the existing policy.',
            'BC learns expert actions from the actual training task code and the current observation. Adapt, after 2,000 updates, has the expert relabel the self-visited states of the controller given the ground-truth code and puts them into half of each batch. It does not correct for the visitation distribution induced by estimation error.',
            'Only the estimator reads the full public history and fixes the code once at the start of each episode. Within BC or Adapt, Point·Gaussian·FM share the controller weights. Truth and Expert are privileged-information diagnostics. Because the controller architecture and the demonstration distribution change together, the primary contrast alone cannot establish an effect specific to FM.']
    lines+=table+['',f'In Local W&B, group by config.method with comparison_suite=Control-{exp}, job_type=eval. Show cumulative_return, mean_cost, cumulative_violation and mean_success on ID/episode and OOD/episode. For training, look at train/updates and train/loss.']
    (d/'episodes.md').write_text('\n'.join(episodes)+'\n')
    (d/'training.md').write_text('\n'.join(train_table(i))+'\n')
    csvout(d/'paired.csv',records)
    report(exp,lines,verdict,sorted(paths),lambda:jobs(i))


if __name__=='__main__':
    build(int(sys.argv[1]))
