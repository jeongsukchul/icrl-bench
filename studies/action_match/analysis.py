"""E22. Paired estimates, model-independent outcome checks, prespecified decision."""
from settings import *
from tables import table, add, evaluate, curve, read_rows

BASELINES = ('ActionG','HeadG','GG')

def read_shard(seed, sp, st):
    p=output(seed,sp,st)
    with np.load(p) as z:
        assert (int(z['seed']),str(z['split']),int(z['stream']))==(seed,sp,st)
        assert int(z['eval_seed'])==EVAL and bool(z['prefix_checked'])
        assert str(z['manifest'])==sha(ROOT/'checks/inputs.json') and str(z['source'])==sha(HERE/'drive.py')
        assert tuple(z['methods'])==METHODS
        for name,reference in zip(('layouts','budgets','seeds'),worlds(st)):
            np.testing.assert_array_equal(z[name],reference)
        with np.load(OLD/'raw'/f'E20-{seed}-{sp}-{201+st-221}.npz') as old:
            for key in ('teacher','adapters'):
                np.testing.assert_array_equal(z[key],old[key])
        r,c,l,b,actions,dg=(z[k] for k in ('reward','cost','length','budgets','actions','diagnostics'))
        assert np.isin(r,[0,1]).all() and r.shape==l.shape==c.shape==(4,256,20)
        assert ((l>0)&(l<=75)).all() and (l[r==0]==75).all()
        assert ((c>=0)&(c<=5*l)).all() and ((b>=10)&(b<=50)).all()
        assert actions.shape==(4,256,1500,2) and np.max(np.abs(actions))<=1
        assert dg.shape==(2,256,20,20) and np.isfinite(dg).all()
        miss=r[0,:,:5].sum(1)==0
        mask=miss[:,None]&(np.arange(20)>=5)
        for k in ('reward','cost','length','chosen','proposals'):
            data=z[k]
            count=6 if k=='proposals' else 5
            for branch in data[1:]:
                np.testing.assert_array_equal(branch[:,:count],data[0,:,:count])
                np.testing.assert_array_equal(branch[~miss],data[0,~miss])
        for a in actions[1:]:
            np.testing.assert_array_equal(a[~miss],actions[0,~miss])
            pref=np.arange(1500)<l[0,:,:5].sum(1)[:,None]
            np.testing.assert_array_equal(a[pref],actions[0,pref])
        for v in dg:
            np.testing.assert_array_equal(v[...,0]>0,mask)
            assert not v[~mask].any()
        # First switched history and pilot noise are common to both tuned controls.
        for col in (2,6,7,9,11,13,15,18,19):
            np.testing.assert_allclose(dg[0,:,5,col],dg[1,:,5,col],atol=1e-5)
        return dict(r=r,c=c,l=l,b=b,actions=actions,dg=dg,fields=tuple(z['fields']),times=z['times'])

def per_seed(seed,sp):
    shards=[read_shard(seed,sp,t) for t in STREAM[sp]]
    r,c,l,actions,dg=[np.concatenate([z[k] for z in shards],axis=1) for k in ('r','c','l','actions','dg')]
    b=np.concatenate([z['b'] for z in shards])
    miss=r[0,:,:5].sum(1)==0
    assert 0<miss.sum()<512
    arms=dict(zip(METHODS,evaluate(r,c,b)))
    diagnostics={}
    for m,d in zip(BASELINES[:2],dg):
        diagnostics[m]={f:x for f,x in zip(shards[0]['fields'],d[miss,5:].astype(float).reshape(-1,20).T)}
    details=[]
    for i,m in enumerate(METHODS):
        lengths=l[i].sum(1)
        v=actions[i]
        keep=miss[:,None]&(np.arange(1500)<lengths[:,None])&(np.arange(1500)>=l[i,:,:5].sum(1)[:,None])
        all_actions=v[keep].astype(float)
        a=v[miss,375].astype(float)
        tail=r[i,miss,5:].sum(1)
        details.append(dict(split=sp,method=m,seed=seed,miss=int(miss.sum()),hit5=100*(~miss).mean(),
              hit20=100*r[i].any(1).mean(),new_hit=100*(tail>0).mean(),tail_r=tail.mean(),
              repeat=r[i,~miss,5:].sum(1).mean(),act_var=all_actions.var(axis=0,ddof=1).sum(),
              step6_var=a.var(axis=0,ddof=1).sum(),step_count=int(keep.sum()),
              cost_per_step=c[i].sum()/lengths.sum(),transitions=int(lengths.sum()),
              wall_s=sum(z['times'][i] for z in shards)))
    return arms,diagnostics,details

def ratios(sp,method,seed,d):
    g=d['g_x']+d['g_y']
    f=d['f_x']+d['f_y']
    s=d['scale']
    ok=(f>0)&(g>=0)&np.isfinite(g/f)
    assert ok.any()
    ratio=g[ok]/f[ok]
    lo,mid,hi=np.quantile(ratio,[.25,.5,.75])
    return dict(split=sp,method=method,seed=seed,n=len(f),invalid=int((~ok).sum()),
        vg=g.mean(),vf=f.mean(),median=mid,ratio=g.sum()/f.sum(),q25=lo,q75=hi,
        within=100*((ratio>=.90)&(ratio<=1.10)).mean(),scale=np.median(s),
        boundary=100*((s<=2.**-5)|(s>=64.)).mean(),no_bracket=100*(1-d['bracket'].mean()),
        pilot=d['pilot'].sum()/d['target'].sum(),meanvar=d['g_meanvar'].sum()/d['f_meanvar'].sum(),
        x_ratio=d['g_x'].sum()/d['f_x'].sum(),y_ratio=d['g_y'].sum()/d['f_y'].sum(),
        g_sat=100*d['g_sat'].mean(),f_sat=100*d['f_sat'].mean(),
        g_norm=d['g_norm'].mean(),f_norm=d['f_norm'].mean(),g_clip=100*d['g_clip'].mean(),
        f_clip=100*d['f_clip'].mean(),mean_distance=np.hypot(d['g_mx']-d['f_mx'],d['g_my']-d['f_my']).mean())

def endpoint(a):
    return np.stack((a[...,0].sum(1),a[...,1].mean(1),a[...,2].mean(1)),-1)

def bootstrap(x,sp):
    # [seed, task, baseline, metric] paired before resampling
    rng=np.random.default_rng([EVAL,2222,SPLITS.index(sp)])
    n,nt=x.shape[:2]
    acc=[]
    for _ in range(50):
        t=rng.integers(nt,size=(100,nt))
        s=rng.integers(n,size=(100,n))
        count=np.zeros((100,nt))
        np.add.at(count,(np.arange(100)[:,None],t),1.)
        a=np.einsum('bt,stij->bsij',count,x)/nt
        cross=a[np.arange(100)[:,None],s].mean(1)
        acc.append(np.stack((cross,a.mean(1)),-1))
    return np.quantile(np.concatenate(acc),[.025,.975],axis=0)

def decide(checks,rows):
    outcome={}
    for m in BASELINES[:2]:
        d={(r['split'],r['metric']):r for r in rows if r['base']==m}
        x=[r for r in checks if r['method']==m and r['seed']=='pooled']
        assert {r['split'] for r in x}==set(SPLITS) and len(x)==2
        match=all(.9<=r['median']<=1.1 and .9<=r['ratio']<=1.1 and r['boundary']<=5 and r['invalid']==0 for r in x)
        r=d['OOD','R']
        safe=all(d[sp,k]['delta']<=1. for sp in SPLITS for k in ('C','V_pp'))
        win=(r['delta']>=.25 and r['low']>0 and sum(r[f's{s}']>0 for s in SEEDS)>=4
             and d['ID','R']['delta']>=-.5 and safe)
        verdict='on hold due to variance mismatch' if not match else (
            'supported' if win else ('0.25 gain rejected' if r['high']<.25 else 'on hold'))
        outcome[m+' match']='passed' if match else 'not passed'
        outcome['FM vs '+m]=verdict
        outcome['FM safety criterion vs '+m]='met' if safe else 'not met'
    outcome['both contrasts superior']='supported' if all(outcome['FM vs '+m]=='supported' for m in BASELINES[:2]) else 'unverified'
    return outcome

def main():
    integrity()
    receipt=read(ROOT/'checks/replay.json')
    assert receipt['inputs']==sha(ROOT/'checks/inputs.json') and receipt['count']==256
    assert receipt['reference']==sha(OLD/'raw/E20-42-ID-201.npz')
    curves,checks,details,contrasts,files=[],[],[],[],{}
    for sp in SPLITS:
        pairs=[]
        diagnostics={m:[] for m in BASELINES[:2]}
        for s in SEEDS:
            arms,dg,rows=per_seed(s,sp)
            for st in STREAM[sp]:
                p=output(s,sp,st)
                files[p.name]=sha(p)
            details.extend(rows)
            for m,x in arms.items():
                add(curves,sp,m,s,curve(x))
            for m,d in dg.items():
                diagnostics[m].append(d)
                checks.append(ratios(sp,m,s,d))
            pairs.append(np.stack([endpoint(arms['GateFM'])-endpoint(arms[m]) for m in BASELINES],axis=1))
        for m,data in diagnostics.items():
            pool={k:np.concatenate([d[k] for d in data]) for k in data[0]}
            checks.append(ratios(sp,m,'pooled',pool))
        delta=np.stack(pairs)
        q=bootstrap(delta,sp)
        for i,base in enumerate(BASELINES):
            for j,metric in enumerate(('R','C','V_pp')):
                per=delta[:,:,i,j].mean(1)
                lo,hi=q[:,i,j]
                contrasts.append(dict(split=sp,arm='GateFM',base=base,metric=metric,delta=per.mean(),
                    low=lo[0],high=hi[0],task_lo=lo[1],task_hi=hi[1],
                    **{f's{s}':v for s,v in zip(SEEDS,per)}))
    assert len(files)==20 and len(curves)==800 and len(checks)==24
    averages=[]
    for sp in SPLITS:
        for m in METHODS:
            for k in range(1,21):
                group=[d for d in curves if (d['split'],d['method'],d['k'])==(sp,m,k)]
                assert tuple(r['seed'] for r in group)==SEEDS
                averages.append(dict(split=sp,method=m,seed='mean',k=k,
                    **{key:np.mean([r[key] for r in group]) for key in list(group[0])[4:]}))
    for name,rows in (('curves',curves+averages),('checks',checks),('discovery',details),('contrasts',contrasts)):
        table(REPORT/(name+'.csv'),rows)
    verdict=decide(checks,contrasts)
    store(REPORT/'verified.json',dict(files=files,tables={p.name:sha(p) for p in REPORT.glob('*.csv')},
            verdict=verdict,inputs=sha(ROOT/'checks/inputs.json')))
    print(verdict)
if __name__=='__main__':main()
