"""Paired ID/OOD validation. Preserve actual costs and separate training and evaluation."""
import json,sys
from itertools import product
import numpy as np
from evidence_spec import *
from results import curves
from commit_report import metrics
from shape_publish import package,report
from outcome_report import fmt

def entry(i,s,m,rows,job='eval',**extra):
    task,n,k,h=TASKS[env(i)][:4]
    meta,_=package(f'E{i}',task+(' memory content' if i in BASE else ' same memory access'),
                   'Free' if i in BASE else 'DPTMemory',m,s,rows,environment=task,
                   eval_seed=test(i),K=k,H=2 if env(i)==90 else h,trials_per_split=n,
                   retained_history=True,protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name,
                   required_baselines=list(DIRECT),**extra)
    meta['job_type']=job
    meta['config'].update(comparison_suite=f'Evidence-E{i}',comparison_variable='memory_content' if i in BASE else 'memory_access',
                          updates=4000 if job=='train' else 0,training_budget='4000 x 64' if job=='train' else 'frozen evaluation')
    meta['tags']+=['full-history','public-memory','paired-eval',task]
    return meta,rows

def training(i):
    jobs=[]
    if i in BASE:return jobs
    for s,m in product(SEEDS,MEM):
        p=modeldir(i,s)/(m+'.msgpack')
        if not p.with_suffix('.json').exists():continue
        meta=json.loads(p.with_suffix('.json').read_text())
        assert meta['sha']==digest(p) and meta['protocol']==digest(PLAN)
        assert meta['rows'][-1]['train/updates']==4000
        exposure=json.loads(p.with_suffix('.exposure').read_text())
        jobs.append(entry(i,s,'Fit'+m,meta['rows'],'train',**exposure))
    return jobs

def measure(i,s,m,anchors):
    e=env(i)
    _,n,k,h,_,_,d,*_=TASKS[e]
    rows=[{'episode':t+1} for t in range(k)]
    data={}
    for sp in SPLITS:
        with np.load(result(i,s,m,sp)) as f:
            assert f['seed']==s and f['split']==sp and f['eval_seed']==test(i) and f['method']==m
            assert f['task']==e and f['protocol']==digest(PLAN)
            fields=['world',{90:'order',81:'starts',80:'keys',86:'starts'}[e]]
            if e in (80,81):
                fields.append('budget')
                assert np.isfinite(f['cost']).all() and f['budget'].shape==(n,)
            for key in fields:
                np.testing.assert_array_equal(anchors.setdefault((sp,key),f[key]),f[key])
            r,l,y=f['reward'],f['length'],f['success']
            assert r.shape==l.shape==y.shape==(n,k) and np.isfinite(r).all()
            assert np.isin(y,[0,1]).all() and ((l>=1)&(l<=h)).all()
            a=metrics(f)
            if m not in (*DIRECT,*MEM):
                np.testing.assert_allclose(f['step_reward'].sum(2)*(15 if e==90 else 1),r,atol=2e-4)
                if e in (80,81):np.testing.assert_allclose(f['step_cost'].sum(2),f['cost'],rtol=1.e-5)
                if m=='PointNoise':
                    v=f['variance']
                    assert v.shape==(n,k,2) and np.isfinite(v).all()
                    a.update(target_variance=v[:,:,0],actual_variance=v[:,:,1],variance_mae=np.abs(v[:,:,0]-v[:,:,1]))
                else:
                    mask,z=f['mask'],f['executed']
                    assert mask.shape==z.shape==(n,k,d) and np.isfinite(z).all()
                    assert not mask[:,0].any() and (mask[:,1:]>=mask[:,:-1]).all()
                    if not m.startswith('Free'):
                        np.testing.assert_array_equal(z[:,1:][mask[:,:-1]],z[:,:-1][mask[:,:-1]])
                        if 'Swap' not in m:np.testing.assert_allclose(z[mask],f['confirmed'][mask],atol=1e-6)
                    if e in (80,81):
                        np.testing.assert_array_equal(mask[:,:,3 if e==81 else 0],r.cumsum(1)>r)
                    if i in BASE and not m.startswith('Free'):
                        head=next(a for a in HEADS if m.endswith(a))
                        refname=('Prior' if m.startswith('PriorSwap') else 'Free')+head
                        with np.load(result(i,s,refname,sp)) as ref:
                            same=~ref['mask'].any(2)
                            if m=='Prior'+head:same[:,1:]=False
                            for field in ('executed','reward','length','success','mask'):
                                np.testing.assert_allclose(f[field][same],ref[field][same],atol=1.e-6)
                    a['retained_pct']=100.*mask.mean(-1)
                    a['known']=mask.any(-1)
                    a['changed']=(mask&(np.abs(z-f['confirmed'])>1e-6)).any(-1)
            params=int(f['nparams'])
            data[sp]=a
        cv=curves(a)
        for t,row in enumerate(rows):
            row.update({sp+'/'+key:float(v[t]) for key,v in cv.items()})
            row[sp+'/episode']=t+1
    return entry(i,s,m,rows,parameters=params),data

def build(i):
    check(i)
    task,n,k,h=TASKS[env(i)][:4]
    folder=out(i)
    anchors,values,paths,jobs={},{},[],[]
    for s,m in product(SEEDS,methods(i)):
        job,data=measure(i,s,m,anchors)
        jobs.append(job)
        for sp in SPLITS:
            paths.append(result(i,s,m,sp))
            values[sp,m,s]=data[sp]
    trained=training(i)
    assert len(trained)==(0 if i in BASE else 6) and len(set(paths))==6*len(methods(i))
    jobs+=trained
    def mat(sp,m):
        return {a:np.stack([values[sp,m,s][a] for s in SEEDS]) for a in values[sp,m,42]}
    def summary(d):
        post=d['post_opportunities'].sum()
        return fmt((d['return'].sum(-1).mean(),d.get('cost',np.array(np.nan)).mean(),
                    d.get('violation',np.array(np.nan)).mean(),d['success'].mean(),
                    d['discovered'][...,-1].mean(),100*d['post_successes'].sum()/post if post else np.nan,
                    d.get('retained_pct',np.array(np.nan)).mean()))
    header='Cumulative Return|Mean Cost|Episode violation %|Success %|Succeeded at least once %|Success % after first success|Fixed dimensions %|'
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
    block=48 if env(i)==90 else n
    weights=np.random.default_rng(test(i)).multinomial(block,np.ones(block)/block,4000)/block
    def cmp(sp,name,left,right):
        r,c,v=left-right
        a=r.mean(0)
        if env(i)==90:
            ix=anchors[sp,'world'].astype(int)
            np.testing.assert_array_equal(np.bincount(ix),np.full(48,32))
            a=np.bincount(ix,weights=a)/32
        lo,hi=np.quantile(weights@a,[.025,.975])
        ds=r.mean(1)
        lines.append(f'|{sp}|{name}|{r.mean():+.4f}|{lo:+.4f} ~ {hi:+.4f}|'+
                     ' / '.join(f'{x:+.4f}' for x in ds)+'|'+fmt([c.mean(),v.mean()])+'|')
        safe=env(i) not in (80,81) or (c.mean()<=max(.01,.05*right[1].mean()) and v.mean()<=1)
        return dict(mean=r.mean(),low=lo,high=hi,seeds=ds,safe=safe)
    summary_rows=[]
    decisions={}
    for sp in SPLITS:
        def average(arm,heads=HEADS):return np.mean([rv[sp,arm+h] for h in heads],0)
        if i in BASE:
            for other in ('Free','Swap'):
                decisions[sp,other]=cmp(sp,'Write − '+other,average('Write'),average(other))
            cmp(sp,'Write − Prior',average('Write'),average('Prior'))
            cmp(sp,'Prior − PriorSwap',average('Prior'),average('PriorSwap'))
            cmp(sp,'(Write−Swap) − (Prior−PriorSwap)',average('Write')-average('Swap'),average('Prior')-average('PriorSwap'))
            for h0 in HEADS:
                for x0,x1 in [('Write','Free'),('Write','Swap'),('Write','Prior'),('Prior','PriorSwap')]:
                    cmp(sp,x0+h0+' − '+x1+h0,rv[sp,x0+h0],rv[sp,x1+h0])
            for arm in ('Swap','PriorSwap'):
                pairs=[mat(sp,arm+h0) for h0 in HEADS]
                num=sum(x['changed'].any(-1).sum() for x in pairs)
                den=sum(x['known'].any(-1).sum() for x in pairs)
                summary_rows.append(f'{sp} {arm} actual swaps among confirmed tasks {num}/{den} ({100*num/max(1,den):.2f}%).')
                if arm=='Swap' and sp=='OOD':exposed=num/max(1,den)
        else:
            for other in (*MEM,'WritePoint','PointNoise'):
                decisions[sp,other]=cmp(sp,'Three-distribution mean − '+other,average('Write',HEADS[1:]),rv[sp,other])
            for a,b in zip(MEM,DIRECT):cmp(sp,a+' − '+b,rv[sp,a],rv[sp,b])
            for a in ('WriteGaussian','WriteGMM4','WriteFM'):
                for b in (*MEM,'WritePoint','PointNoise'):
                    cmp(sp,a+' − '+b,rv[sp,a],rv[sp,b])
            y=mat(sp,'PointNoise')
            summary_rows.append(f"{sp} FM target spread at episode start {y['target_variance'].mean():.6f}, realized noise {y['actual_variance'].mean():.6f}, mean absolute error {y['variance_mae'].mean():.6f}.")
        for m in methods(i):
            for b in DIRECT:
                if m!=b:cmp(sp,m+' − '+b,rv[sp,m],rv[sp,b])
    margin=DELTA[source(i)]
    status=[]
    for (sp,b),a in decisions.items():
        if sp!='OOD':continue
        other=decisions['ID',b]
        if b=='Swap' and exposed<.2:flag='insufficient exposure, on hold'
        elif not(a['safe'] and other['safe']):flag='safety limit exceeded'
        elif other['mean'] < -margin:flag='ID limit exceeded'
        elif a['high']<margin:flag='practical threshold not met'
        elif a['mean']>=margin and a['low']>0 and min(a['seeds'])>0:flag='passed'
        else:flag='on hold'
        status.append(f"vs {b} {a['mean']:+.3f} [{a['low']:+.3f}, {a['high']:+.3f}] {flag}")
    verdict='support candidate' if all(t.endswith('passed') for t in status) else ('expansion stopped' if any(t.endswith(('exceeded','not met')) for t in status) else 'on hold')
    log=['|Seed|Training|Updates|Seconds|Memory exposure / valid labels|Expert queries|New transitions|','|---|---|---|---|---|---|---|']
    for meta,rows in trained:
        cfg=meta['config']
        a=rows[-1]
        log.append(f"|{cfg['seed']}|{cfg['method']}|4000|{a['train/seconds']:.2f}|{cfg['known']} / {cfg['labels']}|{cfg['queries']}|{a['train/fresh_steps']}|")
    log+=['','Existing models were frozen. Parameters are the total of the networks used in evaluation. PointNoise includes the FM used for calibration.','','|Method|Seed|Parameters|ID+OOD evaluation seconds (may include compilation)|','|---|---|---|---|']
    for m,s in product(methods(i),SEEDS):
        secs=0
        for sp in SPLITS:
            with np.load(result(i,s,m,sp)) as f:secs+=float(f['seconds']); params=int(f['nparams'])
        log.append(f'|{m}|{s}|{params}|{secs:.2f}|')
    for file,table in [('episodes',ep),('seeds',seeds),('training',log)]:
        (folder/(file+'.md')).write_text('\n'.join(table)+'\n')
    title='Public memory content' if i in BASE else 'Same memory access'
    decision=verdict+' · '+' · '.join(status)
    front=[f'# E{i} · {task} {title}','',decision,'',
           f'Training 42·43·44, evaluation {test(i)}, {n} each for ID and OOD, K={k} H={2 if env(i)==90 else h}. History kept across episodes. '+('Budget restored every episode.' if env(i) in (80,81) else 'No cost or violation rate.'),
           'The primary comparison is the 4-type mean Write. The swap matches the same mask and time point of a separate train history. Distribution shift and a contradiction penalty remain.' if i in BASE else 'The primary comparison is the mean of the WriteGaussian·WriteGMM4·WriteFM results. Memory adds the public values and mask to the query and was trained from scratch. PointNoise is a spread control using 32 FM samples. Training and compute cost and temporal correlation differ.',
           f'Threshold {margin}. Original tasks reused. The 4,000-draw task-level paired interval does not include training-seed variation. '+('Per 48 rules, OOD order shift. One choice per episode.' if env(i)==90 else ''),
           *summary_rows,'',f'[All episodes](E{i}/episodes.md) · [Per seed](E{i}/seeds.md) · [Training and evaluation cost](E{i}/training.md). In W&B, ID·OOD/episode with cumulative_return, mean_cost, cumulative_violation; for training, train/updates and train/loss.','']
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    report('E'+str(i),front+lines,decision,paths,lambda:jobs)
if __name__=='__main__':build(int(sys.argv[1]))
