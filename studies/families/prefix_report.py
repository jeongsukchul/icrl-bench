"""Reconstruct episode metrics from paired arrays and register local W&B runs."""
import json, numpy as np
from prefix_spec import *
from results import curves, rid
from shape_publish import package,report
from commit_report import metrics

def load(e,s,m,sp):
    with np.load(raw(e,s,m,sp)) as f:d=dict(f)
    _,n,k,h,*_=TASKS[e]
    assert d['split']==sp and d['seed']==s and d['eval_seed']==eval_seed(e)
    assert d['method']==m and d['protocol']==digest(SPEC)
    assert d['reward'].shape==d['length'].shape==d['success'].shape==(n,k)
    assert ((d['length']>0)&(d['length']<=h)).all()
    assert all(np.isfinite(a).all() for a in d.values() if a.dtype.kind in 'fc')
    if e in (80,81):
        assert d['cost'].shape==(n,k) and d['budget'].shape==(n,) and (d['cost']>=0).all()
    if e==82:np.testing.assert_allclose(d['reward'],d['success']*(1-.9*d['length']/h),atol=2e-6)
    return d

def components(e):
    for c in cases(e):
        yield from (b+c for b in bases(e))
        yield from ('Fit'+a+c for a in ('Point','Gaussian','FM'))
        if 'HT' in bases(e):yield 'FitHT'+c

def jobs(e,missing=False):
    title,n,k,h,l,*_=TASKS[e]
    exp=f'E{e}'
    def ready(m,kind):
        return (ROOT/'reports/wandb'/(rid(exp,m,s)+('' if kind=='eval' else kind)+'.json')).exists()
    def job(m,kind,items):
        meta,_=package(exp,title+' Full history','DPT'+cases(e)[0],m,s,items,
            eval_seed=eval_seed(e),K=k,H=2 if e==90 else h,trials_per_split=n,retained_history=True,
            context_length=l if 'Short' in m else k*h,environment=title,
            required_baselines=['DPT','ASTEROID'],evaluation_protocol=SPEC.name,protocol_sha=digest(SPEC))
        meta.update(job_type=kind)
        meta['tags']+=['full-history','compare-fm-gaussian']
        meta['config'].update(comparison_suite=f'Prefix-E{e}',comparison_variable='history_method',
            training_budget='estimator 2000, actor 4000, batch 64',updates=items[-1].get('train/updates',0))
        if kind!='eval':meta['id']+=kind
        return meta,items
    for s in SEEDS:
        for m in components(e):
            path=modeldir(e,s)/(m+'.json')
            if missing and (not path.exists() or ready(m,'train')):continue
            info=json.loads(path.read_text())
            assert info['protocol']==digest(SPEC) and digest(path.with_suffix('.msgpack'))==info['sha']
            items=info['rows']
            assert items[-1]['train/updates']==(2000 if m.startswith('Fit') else 4000)
            yield job(m,'train',items)
        for m in methods(e):
            if missing and (ready(m,'eval') or not all(raw(e,s,m,sp).exists() for sp in SPLITS)):continue
            rows=[{} for _ in range(k)]
            for sp in SPLITS:
                cv=curves(metrics(load(e,s,m,sp)))
                for i,row in enumerate(rows):
                    row[sp+'/episode']=i+1
                    row.update({sp+'/'+f:float(x[i]) for f,x in cv.items()})
            yield job(m,'eval',rows)

def build(e):
    title,n,k,h,l,src,d,a,threshold=TASKS[e]
    lines=[f'# E{e} · {title} · access range to past transitions', '',
        f'Training seeds 42·43·44, evaluation seed {eval_seed(e)}, {n} tasks each for ID and OOD, K={k}, H={2 if e==90 else h}. History kept across episodes.',
        f'Short uses the latest {l}, Full up to {k*h}. Both conditions retrained with the same architecture.' if e!=90 else 'Alchemy has 10 decisions including the automatic submission. Only Full is used.',
        'The budget is applied independently per episode. The violation rate is in % of completed episodes.' if e in (80,81) else 'Cost·budget are not defined.',
        'These are variants that output actions directly from the public history. ASTEROID is trained with new collection at each stage. Exploratory results on reused evaluation tasks.',
        f'[Per-episode metrics and cumulative values, per-seed results](E{e}/episodes.md) · [training amount](E{e}/training.md) · [same-history diagnostic](E{e}/diagnostics.md)']
    if e in ROOM:
        lines+=['','The auxiliary diagnostic changes only the reward location on the same first-episode path and keeps the second episode identical. At the start of the third episode the probability of the correct action and the paired total variation distance were recorded. Since the prefix is artificial, it is excluded from the generalization evaluation.']
        for s in SEEDS:
            f=out(e)/f'read-s{s}.json'
            if f.exists():lines.append(f'- [Seed {s} memory diagnostic](E{e}/{f.name})')
    table=['','|Split|Method|Cumulative Return|Mean Cost|Violation rate %|Discovery %|Success after first success %|','|--|--|--:|--:|--:|--:|--:|']
    episodes=[lines[0],*lines[2:5],'','|Split|Seed|Method|Episode|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Discovery %|','|--|--|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|']
    training=['# Final training amount','','|Seed|Method|Updates|Label candidates|New transitions|Seconds|Final loss|','|--|--|--:|--:|--:|--:|--:|']
    for s in SEEDS:
        for m in components(e):
            row=json.loads((modeldir(e,s)/(m+'.json')).read_text())['rows'][-1]
            training.append(f'|{s}|{m}|'+''.join(f'{row["train/"+f]:.5g}|' for f in ('updates','labels','fresh_steps','seconds','loss')))
    paths=[]
    scores={}
    cv={}
    fmt=lambda x:'—' if x is None else f'{x:.4f}'
    for sp in SPLITS:
        ref=None
        for m in methods(e):
            by=[]
            for s in SEEDS:
                x=load(e,s,m,sp)
                paths.append(raw(e,s,m,sp))
                design={a:x[a] for a in ('keys','starts','world','order','budget') if a in x}
                assert 'world' in design
                if ref is None:ref=design
                assert ref.keys()==design.keys()
                for a in design:np.testing.assert_array_equal(design[a],ref[a])
                by.append(metrics(x))
            vals={a:np.concatenate([t[a] for t in by]) for a in by[0]}
            scores[sp,m]=vals['return'].reshape(3,n,k).sum(-1)
            for s,t in zip((*SEEDS,'all'),[*by,vals]):
                v=curves(t)
                for i in range(k):
                    episodes.append(f'|{sp}|{s}|{m}|{i+1}|'+''.join(fmt(v[a][i] if a in v else None)+'|' for a in
                        ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered')))
            cv[sp,m]=v
            later=vals['post_opportunities'].sum()
            post=100*vals['post_successes'].sum()/later if later else None
            table.append(f'|{sp}|{m}|'+''.join(fmt(v[a][-1] if a in v else None)+'|' for a in
                ('cumulative_return','mean_cost','cumulative_violation','discovered'))+fmt(post)+'|')
    def delta(sp,b):return scores[sp,b+'Full']-scores[sp,b+'Short']
    diff=(scores['OOD','FM1Full']-scores['OOD','Gaussian1Full'] if e==90 else delta('OOD','FM1')-delta('OOD','DPT'))
    idx=np.random.default_rng(eval_seed(e)).integers(n,size=(2000,n))
    lo,hi=np.quantile(diff.mean(0)[idx].mean(1),[.025,.975])
    ok=True
    if e in (80,81):
        ok=all(cv[sp,'FM1Full'][a][-1]-cv[sp,'FM1Short'][a][-1]<=bound for sp in SPLITS
               for a,bound in [('mean_cost',.5),('cumulative_violation',1.)])
    wins=int((diff.mean(1)>0).sum())
    verdict='safety hold' if not ok else 'follow-up candidate' if diff.mean()>=threshold and wins>=2 and lo>0 else 'practically rejected' if hi<threshold else 'on hold'
    name='Full FM1−Gaussian1' if e==90 else '(Full−Short) FM1 − (Full−Short) DPT'
    lines+=['',f'**Original verdict {verdict}** · OOD {name} {diff.mean():+.4f}, 95% task bootstrap [{lo:+.4f}, {hi:+.4f}], threshold {threshold}, positive {wins}/3.',
            'Per-seed differences '+', '.join(f'{s} {v:+.4f}' for s,v in zip(SEEDS,diff.mean(1)))+'. The interval does not include training-seed uncertainty. A practical rejection is not an equivalence verdict.']
    if e!=90:
        for sp in SPLITS:
            lines+=['',sp+' · Full−Short cumulative Return difference '+', '.join(f'{m} {delta(sp,m).mean():+.3f}' for m in bases(e)),
                'Difference between the improvement of FM1 and that of the comparison groups '+', '.join(f'{m} {(delta(sp,"FM1")-delta(sp,m)).mean():+.3f}' for m in ('DPT','ASTEROID','Gaussian1'))]
    lines+=table+['','Hold fixes the initial noise at the first success, and Z the code at that time, from the next episode on. The success rate after the first success is affected by the discovery time and task selection.',
        'In local W&B, group by job_type=eval, config.method and view cumulative_return, mean_cost, cumulative_violation against ID/episode and OOD/episode. Training uses train/updates and train/loss.']
    (out(e)/'episodes.md').write_text('\n'.join(episodes)+'\n')
    (out(e)/'training.md').write_text('\n'.join(training)+'\n')
    if not (out(e)/'diagnostics.md').exists():(out(e)/'diagnostics.md').write_text('Waiting for the offline diagnostic.\n')
    report(f'E{e}',lines,verdict,paths,lambda:jobs(e))

if __name__=='__main__':
    import sys
    build(int(sys.argv[1]))
