from control_checks import *
from shape_publish import package,report
from results import curves
from commit_report import metrics
from functools import lru_cache
from itertools import product
old=('DPTFull','ASTEROIDFull','PointFull','Gaussian1Full','FM1Full')
def settings(e):
    if e==114:return 2026122513,256,3,300,old+REACH,REACH[-3:-1],'TruthFM','FM1Full','Reacher10'
    return 2026122461,50,10,500,old+('BCFM','SawyerTruth')+PUSH,PUSH[4:],'ExpertApproach','ASTEROIDFull','Push'
def parent(e,m):
    if m in old:return 113 if e==114 else 89
    if m in ('BCFM','SawyerTruth'):return 91
    return e
@lru_cache(None)
def read(e,s,m,sp):
    es,n,k,h,*_=settings(e)
    src=parent(e,m)
    if src!=e:d=original(src,s,m,sp)
    else:
        with np.load(raw(e,s,m,sp)) as f:d=dict(f)
        assert d['protocol']==digest(PLAN)
    assert d['method']==m and d['seed']==s and d['eval_seed']==es and d['split']==sp
    for key in ('reward','success','length'):
        assert d[key].shape==(n,k) and np.isfinite(d[key]).all()
    assert (d['length']==h).all() and np.isin(d['success'],[0,1]).all()
    ref=original(parent(e,old[0]),42,old[0],sp)
    np.testing.assert_array_equal(d['world'],ref['world'])
    if e==114:
        np.testing.assert_array_equal(d['starts'],ref['starts'])
        v=d['progress']
        assert v.shape==(n,k) and (v>=0).all() and (v<=10).all()
        np.testing.assert_array_equal(v==10,d['success'])
    elif src==e:
        assert (d['aligned']>=d['ready']).all()
        for field in ('aligned','ready','share','switches'):
            assert d[field].shape==(n,k) and np.isfinite(d[field]).all()
        assert np.isin(d['ready'],[0,1]).all() and (d['share']>=0).all() and (d['share']<=1.00001).all()
    return d
def trainrows(e,s,m):
    path=modeldir(e,s)/(m+'.json')
    a=json.loads(path.read_text())
    assert a['sha']==digest(path.with_suffix('.msgpack')) and a['protocol']==digest(PLAN)
    row=a['rows'][-1]
    assert row['train/updates']==4000 and row['train/labels']==(460800 if e==114 else 160000)
    assert row['train/fresh_steps']==(0 if e==114 else 880000)
    return a['rows']
def jobs(e,partial=False):
    es,n,k,h,methods,trained,main,base,title=settings(e)
    for s in SEEDS:
        for kind,names in [('eval',methods),('train',trained)]:
            for m in names:
                src=parent(e,m)
                if kind=='train':
                    if partial and not (modeldir(e,s)/(m+'.json')).exists():continue
                    rows=trainrows(e,s,m)
                else:
                    if partial and not all(raw(src,s,m,sp).exists() for sp in SPLITS):continue
                    rows=[{} for _ in range(k)]
                    for sp in SPLITS:
                        d=read(e,s,m,sp)
                        cv=curves(metrics(d))
                        if e==114:cv['mean_goals']=d['progress'].mean(0)
                        elif src==e:cv.update(ready_rate=d['ready'].mean(0)*100,expert_share=d['share'].mean(0)*100,
                                               switches=d['switches'].mean(0))
                        for i,row in enumerate(rows):
                            row[sp+'/episode']=i+1
                            row.update({sp+'/'+key:float(v[i]) for key,v in cv.items()})
                name='E'+str(e)
                meta,_=package(name,title+' control',base,m,s,rows,environment=title,evaluation_protocol=PLAN.name,
                    protocol_sha=digest(PLAN),eval_seed=es,K=k,H=h,trials_per_split=n,retained_history=True,
                    required_baselines=['DPT','ASTEROID'],context_length=k*h,source_experiment='E'+str(src),
                    reused=src!=e,shared_reference=m in ('Expert','SawyerTruth'))
                meta['job_type']=kind
                if kind=='train':meta['id']+='train'
                meta['config'].update(comparison_suite=title+'-'+name,training_budget='4000 x 64' if m in trained else 'frozen reference',
                           attempt=2 if m in REACH[-3:-1] else 1,updates=rows[-1].get('train/updates',0))
                meta['tags']+=['full-history','control-diagnostic']
                if partial and (ROOT/'reports/wandb'/(meta['id']+'.json')).exists():continue
                yield meta,rows
def contrast(e,a,b):
    diff=a-b
    v=diff.mean(1)
    rng=np.random.default_rng(2026122500+e)
    n=diff.shape[1]
    draws=diff[rng.integers(0,3,(4000,3,1)),rng.integers(0,n,(4000,1,n))]
    lo,hi=np.quantile(draws.mean((1,2)),[.025,.975])
    cutoff=1 if e==114 else 5
    label='follow-up candidate' if v.mean()>=cutoff and lo>0 and (v>0).all() else 'practically rejected' if hi<cutoff else 'on hold'
    return label,f'{v.mean():+.4f} [95% {lo:+.4f}, {hi:+.4f}] · by seed '+', '.join(f'{x:+.4f}' for x in v)
def build(e):
    validate(e)
    es,n,k,h,methods,trained,main,base,title=settings(e)
    tag='E'+str(e)
    rows=list(jobs(e))
    intro=f'Training 42·43·44, evaluation {es}, {n} tasks each for ID and OOD, K={k} H={h}. Full public transition history kept between episodes. Cost and violation rate undefined. The existing E{parent(e,base)} controls are reused after checking the source hashes and tasks.'
    metric='sequential reach count' if e==114 else 'episode success rate (%p)'
    lines=[f'# {tag} · {title} control diagnostics','',intro,'',f'[All episodes and seeds]({tag}/episodes.md) · [Paired comparison]({tag}/paired.md) · [Training]({tag}/training.md) · [Pre-run supplement]({tag}/extra.md)','']
    ep=['# All episodes',intro,'','|Split|Method|Seed|Episode|Return|Cumulative Return|Reach count or ready %|Success %|Cumulative episode success %|At least once %|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    pairs=['# Paired comparison',intro,'',f'Seed order 42,43,44. Per-task differences are paired under the same goal sequence and initial state, with 4,000-resample intervals drawing seeds and tasks separately with replacement. Exploratory except for the primary contrast. Unit is {metric}.','']
    tr=['# Training cost','Evaluating existing models needs no additional training. Hierarchy reuses the controller pretrained for 4,000 updates on the 225,000 proposed commands of E91 BC.' if e==115 else 'The two ground-truth training arms stopped before the first update at the initial initialization because of an input width error, then were fixed to 20 dimensions and rerun. [Record](attempts.txt).','',
        '|Method|Seed|Updates|Labels|New transitions|Seconds|Final loss|','|---|---|---:|---:|---:|---:|---:|']
    for m,s in product(trained,SEEDS):
        r=trainrows(e,s,m)[-1]
        tr.append(f"|{m}|{s}|4000|{r['train/labels']}|{r['train/fresh_steps']}|{r['train/seconds']:.2f}|{r['train/loss']:.6f}|")
    header='Sequential reach count' if e==114 else 'Push pose entry %'
    lines.extend([f'|Split|Method|Cumulative Return|{header}|Episode success %|At least once %|Episode-1 success %|','|---|---|---:|---:|---:|---:|---:|'])
    diag=[]
    for sp in SPLITS:
        by={}
        for m in methods:
            ds=[read(e,s,m,sp) for s in SEEDS]
            def arr(key):return np.stack([d[key] for d in ds])
            r,y=arr('reward'),arr('success')*100.
            z=arr('progress') if e==114 else arr('ready')*100 if 'ready' in ds[0] else None
            by[m]=((z if e==114 else y).mean(-1),r.sum(-1),y.mean(-1))
            aux='—' if z is None else f'{z.mean():.4f}'
            lines.append(f'|{sp}|{m}|{r.sum(-1).mean():.4f}|{aux}|{y.mean():.3f}|{y.any(-1).mean()*100:.3f}|{y[:,:,0].mean():.3f}|')
            if e==115 and z is not None:
                diag.append(f"- {sp} {m} · XY {100*arr('aligned').mean():.2f}% · ready {z.mean():.2f}% · expert {100*arr('share').mean():.2f}% · mean switches {arr('switches').mean():.2f}")
            for s,ix in [('mean',slice(None)),*zip(SEEDS,range(3))]:
                for j in range(k):
                    aux='—' if z is None else f'{z[ix,...,j].mean():.4f}'
                    ep.append(f'|{sp}|{m}|{s}|{j+1}|{r[ix,...,j].mean():.4f}|{r[ix,...,:j+1].sum(-1).mean():.4f}|{aux}|{y[ix,...,j].mean():.3f}|{y[ix,...,:j+1].mean():.3f}|{100*y[ix,...,:j+1].any(-1).mean():.3f}|')
        extra=[('Truth'+v,v+('' if v=='Point' else '1')+'Full') for v in ('Point','Gaussian','FM')] + [('Truth'+v,'Shuffle'+v) for v in ('Point','Gaussian','FM')]+[('TrainCurrent','TrainTruth'),('TrainTruth','TruthFM')] if e==114 else [(v,'Replay') for v in PUSH if v!='Replay']
        for m,b in dict.fromkeys([(main,base),*extra,*[(m,b) for m in methods[2:] for b in old[:2]]]):
            label,txt=contrast(e,by[m][0],by[b][0])
            dr,dy=[np.mean(a-c) for a,c in zip(by[m][1:],by[b][1:])]
            pairs.append(f'- {sp} {m} − {b} · {txt} · ΔReturn {dr:+.4f} · Δsuccess {dy:+.3f}%p')
            if sp=='OOD' and (m,b)==(main,base):
                verdict=label
                lines[3:3]=['',f'**Original verdict {label}** · OOD {m} − {b} {metric} {txt}. 3 training seeds.']
    if e==114:
        lines+=['','Truth injects the 10 ground-truth pairs into the existing policy; Shuffle injects the ground-truth sequence of another task. TrainTruth was trained and evaluated with the same architecture on the full ground-truth sequence, and TrainCurrent on the one ground-truth pair matching the progress, repeated 10 times. Expert is a single privileged reference. OOD is the outer ring inside the disk. Rewards keep being summed after the last reach.']
    else:
        lines+=['','ExpertApproach intervenes in approach and descent, ExpertLower only in descent, using the public pose. ExpertPush uses the actual goal only in the ready state. Replay re-evaluated the existing ASTEROID with the same engine. BCFM and SawyerTruth were reused from E91. Hierarchy uses a separate goal map and the E91 BC. Push pose entry does not imply contact. [Check against the source](E115/preflight.json)','']+diag
    for name,content in [('episodes',ep),('paired',pairs),('training',tr)]:
        (out(e)/(name+'.md')).write_text('\n'.join(content)+'\n')
    report(tag,lines,verdict,[raw(parent(e,m),s,m,sp) for m,s,sp in product(methods,SEEDS,SPLITS)],lambda:rows)
if __name__=='__main__':
    e=int(sys.argv[1])
    if sys.argv[2:]==['upload']:
        from e40_stream import main
        main(lambda:jobs(e,True))
    else:build(e)
