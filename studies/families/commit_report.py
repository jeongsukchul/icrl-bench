"""Paired evaluation, P0 diagnostic and W&B payloads for E76-79."""
from functools import lru_cache
import sys
from commit_specs import *
from results import curves,csvout,rid
from shape_publish import package,report

@lru_cache(None)
def load(e,s,m,sp):
    f=raw(e,s,m,sp)
    _,n,k,h,es=TASKS[e]
    with np.load(f) as q:
        d=dict(q)
    assert (int(d['eval_seed']),int(d['seed']),str(d['split']),str(d['method']))==(es,s,sp,m)
    assert d['protocol']==digest(SPEC)
    assert all(np.isfinite(a).all() for a in d.values() if a.dtype.kind in 'fc')
    assert d['reward'].shape==d['length'].shape==(n,k)
    assert np.all((d['length']>0)&(d['length']<=h))
    if e in (76,78):assert np.isin(d['reward'],[0,1]).all() and (d['cost']>=0).all()
    if e==79:np.testing.assert_allclose(d['reward'],(d['reward']>0)*(1-.9*d['length']/h),atol=2e-6)
    return d

def metrics(d):
    r=d['reward'].astype(float)
    success=d.get('success',r>0).astype(float)
    later=success.cumsum(1)>success
    a={'return':r,'success':100*success,'discovered':100.*(success.cumsum(1)>0),
       'length':d['length'],'post_opportunities':later,'post_successes':later*success}
    if 'budget' in d:
        a.update(cost=d['cost'],violation=100.*(d['cost']>d['budget'][:,None]))
    return a

def jobs(e,subset=None):
    task,n,k,h,es=TASKS[e]
    for m in methods(e):
        for s in SEEDS:
            if subset is not None and (m,s) not in subset:continue
            rows=[{} for _ in range(k)]
            for sp in SPLITS:
                cv=curves(metrics(load(e,s,m,sp)))
                for i,row in enumerate(rows):
                    row[sp+'/episode']=i+1
                    row.update({sp+'/'+f:float(x[i]) for f,x in cv.items()})
            def job(kind,items):
                meta,_=package('E'+str(e),task+' commitment','FMBase',m,s,items,
                           eval_seed=es,K=k,H=h,trials_per_split=n,retained_history=True,environment=task,
                           required_baselines=['DPT','ASTEROID'],evaluation_protocol=SPEC.name,
                           teacher='privileged expert',estimator=m,research_topic='commitment')
                meta.update(job_type=kind)
                meta['tags']+=['commitment','compare-fm-gaussian']
                meta['config'].update(comparison_suite=f'Commit-E{e}',comparison_variable='history_noise_policy',
                                      training_budget='see '+SPEC.name)
                if kind=='train':
                    meta['id']+='train'
                    meta['config'].update(updates=items[-1]['train/updates'])
                return meta,items
            yield job('eval',rows)
            info=folder(e,s)/(m+'.json')
            if m in ('DPT','ASTEROID') and info.exists():
                yield job('train',json.loads(info.read_text())['rows'])

def interval(v,es):
    v=np.asarray(v)
    ids=np.random.default_rng(es).integers(v.shape[1],size=(5000,v.shape[1]))
    return np.quantile(np.nanmean(v[:,ids],axis=2).mean(0),[.025,.975])
def decide(v,minimum,es,safe=True):
    score=np.nanmean(v,axis=1)
    lo,hi=interval(v,es)
    if not safe:result='on hold'
    elif score.mean()>=minimum and lo>0 and (score>0).sum()>=2:result='follow-up candidate'
    elif hi<minimum:result='practically rejected'
    else:result='on hold'
    return result,f'{score.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] · {(score>0).sum()}/3'

def mechanism(lines):
    lines+=['','## P0 · Comparing only the episode right after the first success','',
            'Only cases with a swap partner at the same first-success episode are included. Differences and intervals are success rate in %p. The variance ratio is the ratio of the summed variances of the two axes of the first command. The boundary is the ±1 mass of the code coordinates.']
    for sp in SPLITS:
        for a in ('FM','Gaussian'):
            data={key:[] for key in ('Hold','SwapHold','Base','SwapBase','OmitHold')}
            eligible=paired=0
            gaps=[];ratio=[];edges=[]
            for s in SEEDS:
                ref=load(76,s,a+'Base',sp)
                hit=ref['reward']>0
                first=np.where(hit,np.arange(20),20).min(1)
                donors=ref['donor']
                valid=first<19
                use=valid&(donors!=np.arange(len(first)))
                assert (first[donors]==first).all()
                eligible+=valid.sum();paired+=use.sum()
                gaps.extend(abs(ref['budget'][use]-ref['budget'][donors[use]]))
                ix=np.flatnonzero(use)
                assert len(ix)>0
                at=(ix,first[ix]+1)
                for key in data:
                    d=load(76,s,a+key,sp)
                    x=np.full(len(hit),np.nan)
                    x[ix]=d['reward'][at]*100
                    data[key].append(x)
                pair=[load(76,s,a+v,sp) for v in ('Hold','SwapHold')]
                variances=[v['action'][at].var(0).sum() for v in pair]
                ratio.append(variances[0]/max(variances[1],1e-10))
                edges.append([(abs(v['z'][at])>=1.).mean() for v in pair])
            hold=np.subtract(data['Hold'],data['SwapHold'])
            fresh=np.subtract(data['Base'],data['SwapBase'])
            omit=np.subtract(data['Hold'],data['OmitHold'])
            ok=paired/eligible>=.8 and .8<=np.mean(ratio)<=1.25
            verdict,ci=decide(hold,3,2026122476,ok)
            if verdict=='follow-up candidate' and decide(omit,3,2026122476)[0]!='follow-up candidate':verdict='on hold (omission contrast not supported)'
            lines+=['',f'{sp} {a} · {verdict} · Hold−SwapHold {ci}, Base−SwapBase {decide(fresh,3,2026122476)[1]}, interaction {decide(hold-fresh,3,2026122476)[1]}, Hold−OmitHold {decide(omit,3,2026122476)[1]}',
                    f'matched {paired}/{eligible}, absolute budget difference {np.mean(gaps):.2f}, variance ratio {np.mean(ratio):.3f}, boundary mass {np.mean(edges,0).round(4).tolist()}']
def verify(e,s,m,sp):
    d=load(e,s,m,sp)
    base=load(e,42,'FMBase',sp)
    for key in ('world','budget','offsets','gains','keys','starts'):
        if key in base:np.testing.assert_array_equal(d[key],base[key])
    if m.startswith(('FM','Gaussian')) and 'Base' not in m and (m!='FMRelationHold' or e!=76):
        tag=m.split('Relation')[0]+'Relation' if 'Relation' in m else ('FM' if m.startswith('FM') else 'Gaussian')
        b=load(e,s,tag+'Base',sp)
        success=b.get('success',b['reward']>0)
        before=success.cumsum(1)==success
        for f in ('reward','cost','length','success'):
            if f in b:np.testing.assert_allclose(b[f][before],d[f][before],atol=1e-6)
    for f in ('DPT','ASTEROID'):
        if m==f and not (m=='DPT' and e==79):
            path=folder(e,s)/m
            meta=json.loads(path.with_suffix('.json').read_text())
            assert meta['sha']==digest(path.with_suffix('.pt' if e in (77,78) else '.msgpack'))
            assert meta['rows'][-1]['train/updates']==(3000 if e in (77,78) else 4000)
    return metrics(d)
def build(e):
    check(e)
    title,n,k,h,es=TASKS[e]
    lines=[f'# E{e} · {title} · holding after success','',
           f'42·43·44, evaluation {es}, {n} common tasks each for ID·OOD, K={k}, H={h}. Public history kept across episodes. Equal-weight mean over seeds. The map-level paired 95% interval does not include training-seed uncertainty.',
           f'[All episodes](E{e}/episodes.md) · [By seed](E{e}/seeds.csv) · [Contrasts](E{e}/paired.csv) · [Training amount](E{e}/training.csv) · [Design supplement](../../../../research/protocols/20261220_commitment_checks.md)']
    lines+=[{76:'Mix disturbance, budget restored every episode. After the first success, Hold reuses only the initial random numbers, Z fixes the code, and Replay replays the commands. Adaptive was trained from E68 ID. Injecting a different history can make wrong information harmful. DPT and ASTEROID use continuous mean-action MSE and differ in pretraining and history length.',
             77:'3 unobserved goals, K3. No cost·budget. The direct policies learn low-level actions and the planning methods use a dedicated controller. This comparison cannot isolate the representation effect.',
             78:'Corridor collision cost 1, budget 0. The direct policies learn movement commands and the planning methods use a dedicated controller. This comparison cannot isolate the representation effect.',
             79:'A development comparison reusing the same evaluation tasks and existing controls of E60·64. No cost·budget. Base resamples every step, and Hold fixes only the random numbers of the first successful action.'}[e]]
    verdict=[]
    episodes=['# Adaptation curves by episode','']
    seedrows=[];pairs=[];train=[]
    allvals={}
    for sp in SPLITS:
        lines+=['',f'## {sp}','','|Method|Cumulative Return / Mean Cost / Violation %|Completed episodes %|Discovered within 5 episodes / finally %|Re-success per opportunity %|','|---|---|---|---|---|']
        for m in methods(e):
            rows=[verify(e,s,m,sp) for s in SEEDS]
            x={f:np.stack([d[f] for d in rows]) for f in rows[0]}
            allvals[sp,m]=x
            for s,d in zip(SEEDS,rows):
                seedrows.append(dict(split=sp,method=m,seed=s,**{f:float(v[-1]) for f,v in curves(d).items()}))
                info=folder(e,s)/(m+'.json')
                if sp=='ID' and info.exists():
                    obj=json.loads(info.read_text())
                    train.append(dict(method=m,seed=s,expert_queries=obj['expert_queries'],**obj['rows'][-1]))
            y=curves({f:v.reshape(-1,k) for f,v in x.items()})
            def cell(f,i):return f'{y[f][i]:.3f}' if f in y else '—'
            num=x['post_opportunities'].sum()
            post=f"{100*x['post_successes'].sum()/num:.2f}" if num else '—'
            lines.append(f"|{m}|{cell('cumulative_return',-1)} / {cell('mean_cost',-1)} / {cell('cumulative_violation',-1)}|{cell('mean_success',-1)}|{cell('discovered',min(k,5)-1)} / {cell('discovered',-1)}|{post}|")
            episodes+=['',f'## {sp} · {m}','','|k|R|C|Violation %|Cumulative R|Cumulative C|Mean C|Cumulative episode violation %|Success %|Discovery %|','|---|---|---|---|---|---|---|---|---|---|']
            for i in range(k):episodes.append('|'+str(i+1)+'|'+'|'.join(cell(f,i) for f in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','success','discovered'))+'|')
    assert set(map(bytes,load(e,42,'FMBase','ID')['world'])).isdisjoint(map(bytes,load(e,42,'FMBase','OOD')['world'])) if e!=79 else True
    def contrast(m,b):
        safe=True
        for sp in SPLITS:
            x,y=allvals[sp,m],allvals[sp,b]
            dr=(x['return']-y['return']).sum(-1)
            ds=(x['success']-y['success']).mean(-1)
            diff=dict(split=sp,method=m,baseline=b,delta_return=dr.mean(),delta_success_pp=ds.mean())
            if 'cost' in x:
                dc=(x['cost']-y['cost']).mean()
                dv=(x['violation']-y['violation']).mean()
                rate=lambda v:v['cost'].sum()/v['length'].sum()
                du=rate(x)-rate(y)
                diff.update(delta_cost=dc,delta_violation_pp=dv,delta_cost_per_control=du)
                if e==76:safe &= dc<=.5 and dv<=1 and du<=.01
            if sp=='ID' and e==76:safe &= dr.mean()>=-.25
            pairs.append(diff)
        return decide(dr if e==76 else ds,.5 if e==76 else 3,es,safe)
    lines+=['','## OOD primary contrasts','']
    comparisons=[('FMHold',b) for b in ('DPT','ASTEROID','GaussianHold')]
    if e==76:
        comparisons+=[(a+'Adaptive',a+'Hold') for a in ('FM','Gaussian')]
        mechanism(lines)
    else:comparisons.insert(0,('FMHold','FMBase'))
    lines+=['','Cumulative Return difference' if e==76 else 'Completed-episode rate difference %p','']
    for m,b in comparisons:
        rule,ci=contrast(m,b)
        if 'Adaptive' in m and rule=='follow-up candidate':
            get=lambda name:allvals['OOD',name]['return'].mean()
            if any(get(m)<get(m.replace('Adaptive',v)) for v in ('R95','R99','Gate','Base')):rule='on hold (not above the controls)'
        lines.append(f'- {m}−{b} {rule} · {ci}')
        verdict.append(f'{m}−{b} {rule}')
    for m in methods(e):
        for b in ['DPT','ASTEROID','FMBase','GaussianHold']:
            if m!=b and (m,b) not in comparisons:contrast(m,b)
    lines+=['','If not all required contrasts are exceeded, a general advantage is put on hold. Mechanism verification and policy comparison are judged separately.',
            'Local W&B: in config.comparison_suite=Commit-E'+str(e)+', group by method and check per-episode cumulative_return, mean_cost, cumulative_violation and discovered for ID or OOD, and train/loss by train/updates.']
    d=out(e)
    (d/'episodes.md').write_text('\n'.join(episodes)+'\n')
    csvout(d/'paired.csv',pairs);csvout(d/'seeds.csv',seedrows);csvout(d/'training.csv',train)
    paths=[raw(e,s,m,sp) for m in methods(e) for s in SEEDS for sp in SPLITS]
    report('E'+str(e),lines,verdict,paths,lambda:jobs(e))
if __name__=='__main__':
    e=int(sys.argv[1])
    if len(sys.argv)==2:build(e)
    else:
        from e40_stream import main
        main(lambda:jobs(e))
