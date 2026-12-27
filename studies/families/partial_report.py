"""Pair within model, environment and seed. Resample Alchemy by rule."""
import json,sys
from itertools import product
import numpy as np
from partial_spec import *
from results import curves
from commit_report import metrics
from shape_publish import package,report
from outcome_report import fmt

def entry(i,s,m,rows,job='eval'):
    task,n,k,h=TASKS[ENV[i]][:4]
    meta,_=package(f'E{i}',task+' partial conditioning',('Whole' if i==140 else 'Write')+'FM',m,s,rows,
                   environment=task,eval_seed=test(i),K=k,H=2 if i==136 else h,trials_per_split=n,
                   retained_history=True,protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name,
                   required_baselines=list(DIRECT))
    meta['job_type']=job
    meta['config'].update(comparison_suite=f'Partial-E{i}',comparison_variable='evidence_mode',
                          updates=2000 if job=='train' else 0,
                          training_budget='2000 x 32 shared' if job=='train' else 'frozen evaluation')
    meta['tags']+=['full-history','partial-context',task]
    return meta,rows

def training(i):
    jobs=[]
    for s,h in product(SEEDS,HEADS):
        m='Fit'+h
        path=modeldir(i,s)/(m+'.msgpack')
        if not path.with_suffix('.json').exists():continue
        for u in range(500,2001,500):
            part=path if u==2000 else path.with_stem(m+str(u))
            info=json.loads(part.with_suffix('.json').read_text())
            assert digest(part)==info['sha'] and info['protocol']==digest(PLAN)
            assert info['rows'][-1]['train/updates']==u
        jobs.append(entry(i,s,m,info['rows'],'train'))
    return jobs

def measure(i,s,m,anchors):
    e=ENV[i]
    _,n,k,h,_,_,d,*_=TASKS[e]
    rows=[{'episode':t+1} for t in range(k)]
    data={}
    for sp in SPLITS:
        path=result(i,s,m,sp)
        with np.load(path) as f:
            assert f['seed']==s and f['split']==sp and f['eval_seed']==test(i) and f['method']==m
            fields=['world',{136:'order',137:'starts',138:'keys',139:'starts',140:'keys'}[i]]
            if i in (137,138):
                fields.append('budget')
                assert np.isfinite(f['cost']).all() and f['budget'].shape==(n,)
            for key in fields:
                np.testing.assert_array_equal(anchors.setdefault((sp,key),f[key]),f[key])
            r,l,y=f['reward'],f['length'],f['success']
            assert r.shape==l.shape==y.shape==(n,k) and np.isfinite(r).all()
            assert np.isin(y,[0,1]).all() and ((l>=1)&(l<=h)).all()
            if m in DIRECT:
                src=SOURCE[i] if i in (137,138) else e
                assert digest(path)==json.loads((out(src)/'check.json').read_text())['sha256'][path.name]
            else:
                assert f['protocol']==digest(PLAN) and f['task']==e
                mask,z=f['mask'],f['executed']
                assert z.shape==mask.shape==(n,k,d) and np.isfinite(z).all()
                np.testing.assert_allclose(f['step_reward'].sum(2)*(15 if i==136 else 1),r,atol=1.e-4)
                if i in (137,138):np.testing.assert_allclose(f['step_cost'].sum(2),f['cost'],rtol=1e-5)
                if i!=140:
                    assert not mask[:,0].any() and (mask[:,1:]>=mask[:,:-1]).all()
                    if not m.startswith('Free'):
                        head=next(a for a in HEADS if m.endswith(a))
                        np.testing.assert_array_equal(z[:,1:][mask[:,:-1]],z[:,:-1][mask[:,:-1]])
                        with np.load(result(i,s,'Free'+head,sp)) as ref:
                            prior=~ref['mask'].any(2)
                            for a in ('executed','reward','length','success','mask'):
                                np.testing.assert_allclose(f[a][prior],ref[a][prior],atol=1e-6)
                        if i==137:
                            gate=mask[:,:,0]
                            np.testing.assert_array_equal(z[:,:,:3].argmax(2)[gate],np.broadcast_to(f['world'][:,0,None],gate.shape)[gate])
                        if i in (137,138):
                            np.testing.assert_array_equal(mask[:,:,3 if i==137 else 0],r.cumsum(1)>r)
                else:assert mask.all()
            a=metrics(f)
            if m not in DIRECT and i!=140:a['retained_pct']=100.*mask.mean(-1)
            data[sp]=a
        cv=curves(a)
        for t,row in enumerate(rows):
            row.update({sp+'/'+key:float(v[t]) for key,v in cv.items()})
            row[sp+'/episode']=t+1
    return entry(i,s,m,rows),data

def build(i):
    check(i)
    task,n,k,h=TASKS[ENV[i]][:4]
    folder=out(i)
    anchors,values,paths,jobs={},{},[],[]
    for s,m in product(SEEDS,methods(i)):
        job,data=measure(i,s,m,anchors)
        jobs.append(job)
        for sp in SPLITS:
            paths.append(result(i,s,m,sp))
            values[sp,m,s]=data[sp]
    trained=training(i)
    assert len(trained)==12 and len(set(paths))==6*len(methods(i))
    jobs+=trained
    def mat(sp,m):
        return {a:np.stack([values[sp,m,s][a] for s in SEEDS]) for a in values[sp,m,42]}
    def summary(d):
        post=d['post_opportunities'].sum()
        return fmt((d['return'].sum(-1).mean(),d.get('cost',np.array(np.nan)).mean(),
                    d.get('violation',np.array(np.nan)).mean(),d['success'].mean(),
                    d['discovered'][...,-1].mean(),100*d['post_successes'].sum()/post if post else np.nan,
                    d.get('retained_pct',np.array(np.nan)).mean()))
    header='Cumulative Return|Mean Cost|Episode violation %|Success %|Succeeded at least once %|Success after first success %|Fixed dimensions %|'
    lines=['|Split|Method|'+header,'|'+'---|'*9]
    seeds=['|Split|Method|Seed|'+header,'|'+'---|'*10]
    ep=['|Split|Method|k|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %|Success %|Cumulative episode success %|Succeeded at least once %|Fixed dimensions %|','|'+'---|'*14]
    rv={}
    def add(sp,m):
        d=mat(sp,m)
        lines.append(f'|{sp}|{m}|'+summary(d)+'|')
        for s in SEEDS:seeds.append(f'|{sp}|{m}|{s}|'+summary(values[sp,m,s])+'|')
        cv=curves({a:v.mean(0) for a,v in d.items()})
        for t in range(k):
            cols=('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','success','mean_success','discovered','retained_pct')
            ep.append(f'|{sp}|{m}|{t+1}|'+fmt(cv[a][t] if a in cv else np.nan for a in cols)+'|')
        rv[sp,m]=np.stack((d['return'].sum(-1),*(d[a].mean(-1) if a in d else np.full((3,n),np.nan) for a in ('cost','violation'))))
    for sp,m in product(SPLITS,methods(i)):add(sp,m)
    lines+=['','|Split|A − B|Δ cumulative Return|Task 95%|42 / 43 / 44|Δ mean Cost|Δ episode violation %p|','|'+'---|'*7]
    baseline='Whole' if i==140 else 'Write'
    main={}
    size=48 if i==136 else n
    mix=np.random.default_rng(test(i)).multinomial(size,np.ones(size)/size,size=4000)/size
    for sp in SPLITS:
        def contrast(title,array):
            r,c,v=array
            byseed=r.mean(1)
            a=r.mean(0)
            if i==136:
                w=anchors[sp,'world'].astype(int)
                np.testing.assert_array_equal(np.bincount(w),np.full(48,32))
                a=np.bincount(w,weights=a)/32
            lo,hi=np.quantile(mix@a,[.025,.975])
            runs=' / '.join(f'{u:+.4f}' for u in byseed)
            lines.append(f'|{sp}|{title}|{r.mean():+.4f}|{lo:+.4f} ~ {hi:+.4f}|{runs}|'+fmt([c.mean(),v.mean()])+'|')
            return r.mean(),lo,hi,byseed,c.mean(),v.mean()
        gains={h:rv[sp,'Cond'+h]-rv[sp,baseline+h] for h in HEADS}
        main[sp]=contrast('Cond − '+baseline+' (mean of 4)',np.mean(list(gains.values()),0))
        for head in HEADS:
            for a,b in [('Cond',baseline),('Cond','Input'),('Input',baseline)]+([] if i==140 else [('Write','Free'),('Cond','Free')]):
                contrast(a+head+' − '+b+head,rv[sp,a+head]-rv[sp,b+head])
            if head!='FM':contrast('conditioning effect FM − '+head,gains['FM']-gains[head])
            for m in DIRECT:contrast('Cond'+head+' − '+m,rv[sp,'Cond'+head]-rv[sp,m])
    dr,lo,hi,ds,_,_=main['OOD']
    drid=main['ID'][0]
    safe=all(main[sp][4]<=max(.01,anchors[sp,'budget'].mean()*.05) and main[sp][5]<=1 for sp in SPLITS) if i in (137,138) else True
    if not safe:decision='expansion stopped (safety limit exceeded)'
    elif drid < -DELTA[i]:decision='expansion stopped (ID drop limit exceeded)'
    elif hi<DELTA[i]:decision='expansion stopped (below practical threshold)'
    elif dr>=DELTA[i] and lo>0 and min(ds)>0:decision='replication candidate'
    else:decision='on hold'
    log=['|Seed|Method|Updates|Seconds|Final loss|','|'+'---|'*5]
    for meta,rows in trained:
        last=rows[-1]
        log.append(f"|{meta['config']['seed']}|{meta['config']['method']}|2000|{last['train/seconds']:.2f}|{last['train/loss']:.5f}|")
    for file,table in [('episodes',ep),('seeds',seeds),('training',log)]:
        (folder/(file+'.md')).write_text('\n'.join(table)+'\n')
    details={136:'Each rule row confirmed by the first +15 is fixed. Order OOD. 32 tasks for each of 48 rules. Resampling by rule.',
             137:'The corridor is confirmed by a safe pass. The reached y is an approximation of the goal center. Once the goal is also fixed, no residual dimension remains.',
             138:'The reached xy is a proxy measured by the sensor. The xy of the 8 hazards keeps being estimated.',
             139:'Each goal confirmed by observed progress and the recorded fingertip position is fixed. An approximation of the goal center. Success requires reaching all three goals.',
             140:'Separate structural diagnostic. The public goal linear term is given from the first episode. Whole predicts everything, Input predicts everything conditioned on the public term, and Cond predicts the private residual, then adds the public term and applies tanh. The dynamic confirmation effect is not measured.'}
    label=f'E{i}'
    front=[f'# {label} · {task} partial conditioning','',
           f'{decision}. Mean of 4 Cond−{baseline} OOD cumulative Return {dr:+.4f} [{lo:+.4f}, {hi:+.4f}], ID {drid:+.4f}. Threshold {DELTA[i]}.',
           f'Training seeds 42·43·44, evaluation {test(i)}, {n} each for ID·OOD, K={k} H={2 if i==136 else h}, history kept across episodes. '+('Budget reset every episode.' if i in (137,138) else 'Cost·budget·violation rate not applicable.'),
           details[i],'' if i==140 else 'Free re-estimates everything. Write overwrites after estimation. Input feeds the confirmed values and overwrites after predicting everything. Cond applies loss·generation only to unconfirmed dimensions. In all four conditions, codes and rewards before the first confirmation were verified to match.',
           f'384 shared training histories from E{SOURCE[i]}, 2,000×32 per estimator, joint training with mixed modes. E{CTRL[i]} Adapt controller frozen. DPTFull and ASTEROIDFull are separate action policies on the existing identical evaluation worlds.',
           'Paired bootstrap of 4,000 draws over shared worlds. Exploratory results with fixed models on development tasks; intervals do not include training-seed uncertainty. Per-estimator and post-discovery conditional statistics are secondary analyses. Fixed dimensions is the share of dimensions that could be fixed, also under Free.',
           f'[Episodes 1~{k}]({label}/episodes.md) · [per seed]({label}/seeds.md) · [training]({label}/training.md). W&B: train/updates versus train/loss, ID or OOD/episode versus cumulative_return, mean_success and, where applicable, mean_cost, cumulative_violation.','']
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    report(label,front+lines,decision,paths,lambda:jobs)
if __name__=='__main__':build(int(sys.argv[1]))
