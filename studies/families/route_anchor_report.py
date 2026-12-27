"""E121. Recalculate from per-world results, with E120 integrity checks."""
import json
from itertools import product
from pathlib import Path
from functools import lru_cache
from route_anchor import *
import route_memory_report as old
from usage_report import interval, fmt
from results import curves
from commit_report import metrics
from shape_publish import report, package

def path(s,m,sp):
    return raw(E,s,m,sp) if m.startswith('First') else old.path(s,m,sp)

@lru_cache(None)
def load(s,m,sp):
    file=path(s,m,sp)
    if not m.startswith('First'):
        assert digest(file)==json.loads((out(120)/'check.json').read_text())['sha256'][file.name]
        return old.load(s,m,sp)
    with np.load(file) as f: d=dict(f)
    ref=load(s,m.replace('First','Memory'),sp)
    assert d['seed']==s and d['method']==m and d['split']==sp and d['eval_seed']==2026122478 and d['protocol']==digest(SPEC)
    for k in ('world','starts','budget'):np.testing.assert_equal(d[k],ref[k])
    r,c,z,p=d['reward'],d['cost'],d['z'],d['probe']
    assert r.shape==(256,20) and np.isfinite(z).all() and np.all(d['budget']==0)
    assert p.shape==(256,20,2,2,N) and np.isfinite(p).all()
    assert np.array_equal(r,d['success']) and np.isin(c,[0,1]).all() and (r+c<=1).all()
    assert ((d['length']>=1)&(d['length']<=75)).all() and (d['length'][r+c==0]==75).all()
    assert (d['passed']>=r).all() and np.array_equal(d['distance']<.115,r)
    assert np.isin(z[:,:,:3],[0,1]).all() and (z[:,:,:3].sum(-1)==1).all()
    n=r.cumsum(1)-r
    y0=d['final_xy'][np.arange(len(r)),r.argmax(1),1]
    np.testing.assert_equal(z[:,:,3],np.where(n>0,y0[:,None],d['proposed_y']))
    np.testing.assert_allclose(p[n==0][:,:,0],p[n==0][:,:,1],atol=1e-5)
    same=(ref['reward'].cumsum(1)-ref['reward'])<2
    for k in ('reward','cost','length','passed'):np.testing.assert_equal(d[k][same],ref[k][same])
    for k in ('z','final_xy'):np.testing.assert_allclose(d[k][same],ref[k][same],atol=1e-5)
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
            if 'probe' in d:
                for i,k in enumerate(KINDS):
                    err=np.abs(d['probe'][:,:,i]-d['world'][:,1,None,None,None]).mean((0,3))
                    v[k+'_shadow_mae']=err[:,0]
                    v[k+'_mask_delta']=err[:,1]-err[:,0]
            for i,row in enumerate(rows):
                row[sp+'/episode']=i+1
                row.update({sp+'/'+k:float(t[i]) for k,t in v.items()})
        meta,_=package('E121','HiddenRoute first success','MemoryFM',m,s,rows,environment='HiddenRoute',
              evaluation_protocol=SPEC.name,protocol_sha=digest(SPEC),eval_seed=2026122478,K=20,H=75,trials_per_split=256,
              retained_history=True,required_baselines=['DPT','ASTEROID'],context_length=1500,
              source_experiment=path(s,m,'ID').name.split('-')[0],reused=not m.startswith('First'))
        meta['job_type']='eval'
        meta['config'].update(comparison_suite='Usage-E121',comparison_variable='first_vs_latest_success',training_budget='frozen, 0 updates')
        meta['tags']+=['full-history','success-memory']
        yield meta,rows

if __name__=='__main__' and sys.argv[1:]==['upload']:
    from e40_stream import main
    main(lambda:iter(list(jobs())))

def build():
    lag=['# Fixed group after the first success','For seed×world pairs where both methods succeeded within 10 episodes, the first success episode of each method was set as τ. Later failures are included as well. The direction is positive when pointing from the actual goal toward the corridor center. The actual final position also includes collisions and timeouts.','',
         '|Split|Method|Count|After τ|Return|Cost|Violation %|Timeout %|Input y bias|Final y bias|Final distance|',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    probe=['# y predictions of the two estimators on the same history','The same group as lag. τ+0 is the start of the first success episode, so the success is not known yet. For each row, estimates use the same 8 separate noise draws on the same public history. The sample mean is used only for measurement. Even with only the positive reward set to 0, termination and position remain. Masked histories can be outside the training distribution. The mean error is the absolute error between the mean of the 8 samples and the ground truth.','',
           '|Split|History source|Count|After τ|Estimator|Sample MAE|Mean error|Sample standard deviation|Reward-masked MAE|Δ MAE|','|---|---|---:|---:|---|---:|---:|---:|---:|---:|']
    comparisons = {}
    records=list(jobs())
    assert len(records)==36
    intro='Seeds 42·43·44, evaluation 2026122478. 256 tasks each for ID·OOD, K=20 H=75, all completed public transitions kept and budget 0 restored every episode. Cost 1 per collision. Movement scale ID 0.9–1.1, OOD 0.68–0.86. An exploratory evaluation using existing tasks.'
    lines=['# E121 · HiddenRoute fixing the first success location','',intro,'',
           'The E81 full-history estimators and the E93 Adapt controller were fixed. Project converts only the estimated corridor to one-hot. Memory overwrites y with the latest success end y from the episode after a success and keeps it after failures as well. TruthAdapt is a reference that knows the ground truth. First fixes the first-success end y afterwards. Results other than First were reused from E120. No new training.','',
           '[All episodes and seeds](E121/episodes.md) · [paired differences](E121/paired.md) · [after success](E121/lag.md) · [same-history check](E121/probe.md) · [design review](../checks/E121-design.md) · [pre-run supplement](E121/extra.md) · [design](E121/registered.md)','',
           '|Split|Method|Cumulative Return|Mean cost|Violation %|First discovery %|','|---|---|---:|---:|---:|---:|']
    paired=['# Paired comparison',intro,'Differences are the former method minus the latter. 95% intervals from 4000 crossed resamples of seeds and worlds. Seed order 42·43·44. Secondary contrasts not corrected for multiple comparisons.','',
            '|Split|Method|Baseline|Δ cumulative Return [95%] and per seed|Δ mean cost|Δ violation %p|','|---|---|---|---|---:|---:|']
    ep=['# All episodes',intro,'','|Split|Method|Seed|Episode|Return|Cumulative Return|Cost|Cumulative cost|Mean cost|Violation %|Cumulative episode violation %|Discovery rate %|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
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
        pairs=[('First'+k,b+k) for k in KINDS for b in ('Memory','Project')]
        pairs += [('FirstFM','FirstGaussian')]+[(a,b) for a in ARMS for b in ARMS[:2] if a!=b]
        for a,b in pairs:
            dc=(vals[a][1]-vals[b][1]).mean()
            dr=vals[a][0]-vals[b][0]
            comparisons[sp,a,b]=dr,dc
            paired.append(f'|{sp}|{a}|{b}|{fmt(dr,E)}|{dc:+.5f}|{100*dc:+.3f}|')
        if sp=='ID': lines+=['',*lines[8:10]]
        tau={k:np.where(arr('Project'+k,'success'),np.arange(20),20).min(-1) for k in KINDS}
        i,w=np.where(np.maximum(*tau.values())<10)
        if sp=='OOD':assert len(i)==353
        last={}
        for k in KINDS:
            t=tau[k][i,w]
            for arm in ('Project','Memory','First'):
                m=arm+k
                world=arr(m,'world')[i,w]
                direction=np.sign((world[:,0]-1)*.6-world[:,1])
                for delta in (1,2,3,5,10):
                    ix=(i,w,t+delta)
                    r,c=[arr(m,key)[ix].mean(dtype=float) for key in ('reward','cost')]
                    timeout=1-r-c
                    bias=((arr(m,'z')[ix][:,3]-world[:,1])*direction).mean()
                    end=arr(m,'final_xy')[ix]
                    actual=((end[:,1]-world[:,1])*direction).mean()
                    dist=arr(m,'distance')[ix].mean()
                    lag.append(f'|{sp}|{m}|{len(i)}|{delta}|{r:.4f}|{c:.4f}|{100*c:.2f}|{100*timeout:.2f}|{bias:+.4f}|{actual:+.4f}|{dist:.4f}|')
                    if delta==10:last[m]=(timeout,bias)
            draws=arr('First'+k,'probe')
            for delta in (0,1,10):
                for j,kind in enumerate(KINDS):
                    samples=draws[i,w,t+delta,j]
                    err=np.abs(samples-world[:,1,None,None]).mean((0,2))
                    center=np.abs(samples[:,0].mean(1)-world[:,1]).mean()
                    sd=samples[:,0].std(1,ddof=1).mean()
                    probe.append(f'|{sp}|First{k}|{len(i)}|{delta}|{kind}|{err[0]:.5f}|{center:.5f}|{sd:.5f}|{err[1]:.5f}|{err[1]-err[0]:+.5f}|')
    def safe(b):return all(comparisons[sp,'FirstFM',b][1]<=.01 for sp in SPLITS)
    x=comparisons['OOD','FirstFM','MemoryFM'][0]
    y=comparisons['OOD','FirstFM','ProjectFM'][0]
    lo,hi=interval(x,E)
    mechanism=all(a<b for a,b in zip(last['FirstFM'],last['MemoryFM']))
    ok=x.mean()>=.6 and lo>0 and (x.mean(1)>0).all() and safe('MemoryFM') and mechanism
    win=y.mean()>=.6 and interval(y,E)[0]>0 and safe('ProjectFM')
    result='repeated-update loss supported' if ok else 'practically rejected' if hi<.6 else 'on hold'
    lines[3:3]=['',f'**Original verdict {result}** · OOD FirstFM−MemoryFM {fmt(x,E)}. Criterion on the violation-rate increase {"passed" if safe("MemoryFM") else "not met"}, reduction of timeouts·corridor-direction bias {"confirmed" if mechanism else "unverified"}.',
                '',f'FirstFM−ProjectFM {fmt(y,E)}. Practical-advantage criterion over the existing scheme {"passed" if win else "not met"}. 95% intervals from crossed resampling of seeds and worlds.']
    lines+=['','The same development tasks as E120 were used. The special nature of the first success point and the effect of the number of later updates are not separated. The input bias of the fixed group is structurally determined by the fixing intervention. The reward-only masked condition does not remove all success information.',
            'In local W&B, compare cumulative_return, mean_cost, cumulative_violation, y_mae on ID/episode and OOD/episode.']
    for name,body in [('paired',paired),('episodes',ep),('lag',lag),('probe',probe)]:
        (D/(name+'.md')).write_text('\n'.join(body)+'\n')
    files=[Path(__file__).parent/name for name in ('route_anchor.py','route_anchor_report.py','route_anchor_audit.py','control_run.py','prefix_world.py','prefix_model.py')]
    files+=[D/'extra.md',SPEC,*Path(__file__).parent.glob('route_memory*.py'),Path(__file__).with_name('prefix_spec.py')]
    files+=[modeldir(81,s)/('Fit'+k+'Full.msgpack') for s,k in product(SEEDS,KINDS)]
    files+=list((ROOT/'models/E93').glob('s*/Adapt.msgpack'))
    write(D/'sources.json',sha256={str(p.relative_to(REPO)):digest(p) for p in files})
    report('E121',lines,result,[path(s,m,sp) for s,m,sp in product(SEEDS,ARMS,SPLITS)],lambda:records)
if __name__=='__main__' and len(sys.argv)==1:build()
