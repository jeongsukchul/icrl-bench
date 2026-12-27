"""Paired checks of the first-success intervention, E120."""
import json
from itertools import product
from pathlib import Path
from functools import lru_cache
from route_memory import *
from usage_report import read as parent,interval,fmt
from usage_spec import src
from results import curves
from commit_report import metrics
from shape_publish import report,package

def path(s,m,sp):
    return raw(E if m.startswith('Memory') else src(116,m),s,m,sp)

@lru_cache(None)
def load(s,m,sp):
    if not m.startswith('Memory'):
        file=path(s,m,sp)
        assert json.loads((out(116)/'check.json').read_text())['sha256'][file.name]==digest(file)
        return parent(116,s,m,sp)
    with np.load(path(s,m,sp)) as f:d=dict(f)
    ref=load(s,m.replace('Memory','Project'),sp)
    assert d['seed']==s and d['method']==m and d['split']==sp and d['eval_seed']==2026122478 and d['protocol']==digest(SPEC)
    for k in ('world','starts','budget'):np.testing.assert_equal(d[k],ref[k])
    r,c,z=d['reward'],d['cost'],d['z']
    assert r.shape==(256,20) and np.isfinite(z).all() and np.all(d['budget']==0)
    assert np.array_equal(r,d['success']) and np.isin(c,[0,1]).all() and (r+c<=1).all()
    assert ((d['length']>=1)&(d['length']<=75)).all() and (d['length'][r+c==0]==75).all()
    assert (d['passed']>=r).all() and np.array_equal(d['distance']<.115,r)
    assert np.isin(z[:,:,:3],[0,1]).all() and (z[:,:,:3].sum(-1)==1).all()
    available=np.zeros(256,bool)
    last=np.zeros(256)
    for t in range(20):
        np.testing.assert_equal(z[:,t,3],np.where(available,last,d['proposed_y'][:,t]))
        last=np.where(r[:,t]>0,d['final_xy'][:,t,1],last)
        available|=r[:,t]>0
    same=ref['reward'].cumsum(1)==ref['reward']
    for k in ('reward','cost','length','passed'):np.testing.assert_equal(d[k][same],ref[k][same])
    for k in ('z','final_xy'):np.testing.assert_allclose(d[k][same],ref[k][same],atol=1e-5)
    nxt=np.where(ref['success'],np.arange(20),20).min(1)+1
    i=np.where(nxt<20)[0]
    np.testing.assert_allclose(d['proposed_y'][i,nxt[i]],ref['z'][i,nxt[i],3],atol=1e-5)
    np.testing.assert_equal(z[i,nxt[i],:3],ref['z'][i,nxt[i],:3])
    return d

def jobs():
    check()
    for s,m in product(SEEDS,ARMS):
        rows=[{} for _ in range(20)]
        for sp in SPLITS:
            d=load(s,m,sp)
            v=curves(metrics(d))
            if 'z' in d:
                v['y_mae']=np.abs(d['z'][:,:,3]-d['world'][:,1,None]).mean(0)
            for i,row in enumerate(rows):
                row[sp+'/episode']=i+1
                row.update({sp+'/'+k:float(t[i]) for k,t in v.items()})
        meta,_=package('E120','HiddenRoute success memory','ProjectGaussian',m,s,rows,environment='HiddenRoute',
              evaluation_protocol=SPEC.name,protocol_sha=digest(SPEC),eval_seed=2026122478,K=20,H=75,trials_per_split=256,
              retained_history=True,required_baselines=['DPT','ASTEROID'],context_length=1500,
              source_experiment=path(s,m,'ID').name.split('-')[0],reused=not m.startswith('Memory'))
        meta['job_type']='eval'
        meta['config'].update(comparison_suite='Usage-E120',comparison_variable='success_y_memory',training_budget='frozen, 0 updates')
        meta['tags']+=['full-history','success-memory']
        yield meta,rows

if __name__=='__main__' and sys.argv[1:]==['upload']:
    from e40_stream import main
    main(lambda:iter(list(jobs())))

def build():
    records=list(jobs())
    assert len(records)==30
    intro='Seeds 42·43·44, evaluation 2026122478. 256 tasks each for ID·OOD, K=20 H=75, all completed public transitions kept and budget 0 restored every episode. Cost 1 per collision. Movement scale ID 0.9–1.1, OOD 0.68–0.86. An exploratory evaluation using existing tasks.'
    lines=['# E120 · HiddenRoute memory of the last success location','',intro,'',
           'The E81 full-history estimators and the E93 Adapt controller were fixed. Project converts only the estimated corridor to one-hot. Memory overwrites y with the latest success end y from the episode after a success and keeps it after failures as well. TruthAdapt is a reference that knows the ground truth. Results other than Memory were reused from E116. No new training.','',
           '[All episodes and seeds](E120/episodes.md) · [paired differences](E120/paired.md) · [after success](E120/diagnostics.md) · [design](E120/registered.md)','',
           '|Split|Method|Cumulative Return|Mean cost|Violation %|First discovery %|','|---|---|---:|---:|---:|---:|']
    paired=['# Paired comparison',intro,'Differences are the former method minus the latter. 95% intervals from 4000 crossed resamples of seeds and worlds. Seed order 42·43·44. Secondary contrasts not corrected for multiple comparisons.','',
            '|Split|Method|Baseline|Δ cumulative Return [95%] and per seed|Δ mean cost|Δ violation %p|','|---|---|---|---|---:|---:|']
    ep=['# All episodes',intro,'','|Split|Method|Seed|Episode|Return|Cumulative Return|Cost|Cumulative cost|Mean cost|Violation %|Cumulative episode violation %|Discovery rate %|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    diag=['# Diagnostic after the first success',intro,'Up to the original success time of each estimator, reward, cost, passing and length matched the reused experiment. At the episode after the first success, agreement of the corridor selection and numeric agreement of y before replacement (absolute tolerance 1e−5) were confirmed. The history can differ afterwards. Shared post-success is after both methods have experienced success and is a post-hoc conditional statistic.','',
          '|Split|Method|Segment|Episodes|Episode Return|Mean cost|Violation %|y MAE|Corridor correct %|Timeout %|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    safe=True
    for sp in SPLITS:
        vals={}
        def arr(m,k):return np.stack([load(s,m,sp)[k] for s in SEEDS])
        for m in ARMS:
            for key in ('world','starts','budget'):
                x=arr(m,key)
                np.testing.assert_equal(x,np.broadcast_to(load(42,'DPTFull',sp)[key],x.shape))
            r,c=arr(m,'reward').astype(float),arr(m,'cost').astype(float)
            vals[m]=(r.sum(-1),c.mean(-1))
            lines.append(f'|{sp}|{m}|{r.sum(-1).mean():.4f}|{c.mean():.4f}|{100*c.mean():.3f}|{100*r.any(-1).mean():.3f}|')
            for seed,ix in [('mean',slice(None)),*zip(SEEDS,range(3))]:
                for j in range(20):
                    w=slice(j+1)
                    ep.append(f'|{sp}|{m}|{seed}|{j+1}|{r[ix,...,j].mean():.4f}|{r[ix,...,w].sum(-1).mean():.4f}|{c[ix,...,j].mean():.4f}|{c[ix,...,w].sum(-1).mean():.4f}|{c[ix,...,w].mean():.4f}|{100*c[ix,...,j].mean():.3f}|{100*c[ix,...,w].mean():.3f}|{100*r[ix,...,w].any(-1).mean():.3f}|')
        tau={k:np.where(arr('Project'+k,'success'),np.arange(20),20).min(-1)[...,None] for k in KINDS}
        for m in ARMS[-4:]:
            time=np.arange(20)
            first=tau['FM' if m.endswith('FM') else 'Gaussian']
            r,c=arr(m,'reward'),arr(m,'cost')
            z,w=arr(m,'z'),arr(m,'world')
            err=np.abs(z[...,3]-w[:,:,1,None])
            gate=z[...,:3].argmax(-1)==w[:,:,0,None]
            for label,mask in [('episode after success',time==first+1),('after success',time>first),('shared post-success',time>np.maximum(*tau.values()))]:
                diag.append(f'|{sp}|{m}|{label}|{mask.sum()}|{r[mask].mean():.4f}|{c[mask].mean():.4f}|{100*c[mask].mean():.3f}|{err[mask].mean():.4f}|{100*gate[mask].mean():.3f}|{100*(r+c==0)[mask].mean():.3f}|')
        def gap(a,b):return vals[a][0]-vals[b][0]
        for a,b in [('Memory'+k,'Project'+k) for k in KINDS]+[('ProjectFM','ProjectGaussian'),('MemoryFM','MemoryGaussian')]+[(a,b) for a in ARMS for b in ARMS[:2] if a!=b]:
            dc=(vals[a][1]-vals[b][1]).mean()
            if a.startswith('Memory') and b.startswith('Project'):safe &= dc<=.01
            paired.append(f'|{sp}|{a}|{b}|{fmt(gap(a,b),E)}|{dc:+.5f}|{100*dc:+.3f}|')
        before=gap('ProjectFM','ProjectGaussian')
        after=gap('MemoryFM','MemoryGaussian')
        effect=before-after
        lines+=['',f'{sp} gap reduction {fmt(effect,E)}. Remaining FM−Gaussian gap {fmt(after,E)}.','']
        if sp=='ID':lines+=lines[8:10]
    lo,hi=interval(effect,E)
    al,ah=interval(after,E)
    close=(al>-.6 and ah<.6)
    ok=effect.mean()>=.6 and lo>0 and (effect.mean(1)>0).all() and gap('MemoryGaussian','ProjectGaussian').mean()>=.6 and abs(after.mean())<=abs(before.mean())/2 and safe
    result='follow-up candidate' if ok else 'practically rejected' if hi<.6 else 'on hold'
    lines[3:3]=['',f'**Original verdict {result}** · OOD improvement of Gaussian minus the improvement of FM {fmt(effect,E)}. Threshold +0.6. Safety condition {"passed" if safe else "not met"}. Residual gap within ±0.6 condition {"passed" if close else "not met"}.']
    lines+=['The first success time and the remaining opportunities differ per estimator, and the post-success y intervention also affects the whole subsequent history. Gap reduction alone cannot identify multimodality or information loss as the cause.',
            'In W&B, compare cumulative_return, mean_cost, cumulative_violation, y_mae per ID/episode·OOD/episode.']
    for name,body in [('paired',paired),('episodes',ep),('diagnostics',diag)]:
        (D/(name+'.md')).write_text('\n'.join(body)+'\n')
    files=[Path(__file__).parent/name for name in ('route_memory.py','route_memory_report.py','control_run.py','prefix_world.py','prefix_model.py')]
    files+=[modeldir(81,s)/('Fit'+k+'Full.msgpack') for s,k in product(SEEDS,KINDS)]
    write(D/'sources.json',sha256={str(p.relative_to(REPO)):digest(p) for p in files})
    report('E120',lines,result,[path(s,m,sp) for s,m,sp in product(SEEDS,ARMS,SPLITS)],lambda:records)
if __name__=='__main__' and len(sys.argv)==1:build()
