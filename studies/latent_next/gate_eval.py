"""E20. No fitting. Within-seed common-prefix comparisons and two crossed intervals."""
import numpy as np
from config_next import *
from lineage import validate_replay
from tables import tensors, table, evaluate, add, curve, finish

def per_seed(seed,sp,files):
    runs=[]
    with np.load(BASE/'raw'/f'E18-{seed}-{sp}.npz') as old:
        for st in STREAM['E20'][sp]:
            a=tensors('E20',seed,sp,st,files)
            assert a['prefix_checked'] and list(a['methods'])==['GG','GF','SpreadG']
            assert int(a['stream'])==st and a['teacher']==old['teacher_sha']
            np.testing.assert_array_equal(a['adapters'],old['adapter_sha'])
            for k in ('reward','length','cost','proposals'):
                v=a[k][:,:,:5+(k=='proposals')]
                for b in v[1:]: np.testing.assert_array_equal(b,v[0])
            runs.append(a)
    r,c,l=[np.concatenate([a[k] for a in runs],axis=1) for k in ('reward','cost','length')]
    budget=np.concatenate([a['budgets'] for a in runs])
    diag=np.concatenate([a['diagnostics'] for a in runs])
    assert r.shape==(3,512,20) and diag.shape==(512,20,6)
    miss=r[0,:,:5].sum(1)==0
    assert 0<miss.sum()<512
    for v in (r,c,l):np.testing.assert_array_equal(v[2,~miss],v[0,~miss])
    valid=miss[:,None]&(np.arange(20)>=5)
    np.testing.assert_array_equal(diag[...,0]>0,valid)
    scale,wide,fm,actwide,actfm,base=diag[valid].astype(float).T
    assert np.isfinite(diag).all() and (diag>=0).all()
    ratio=wide[fm>0]/fm[fm>0]
    clip=(scale==.25)|(scale==4.)
    summary=dict(split=sp,seed=seed,missing_pct=miss.mean()*100,scale=np.median(scale),
                 ratio_median=np.median(ratio),clip_pct=100*clip.mean(),invalid=int((fm==0).sum()),
                 act_spread=actwide.mean(),act_fm=actfm.mean(),spread_n=len(scale))
    g,f,w=evaluate(r,c,budget)
    d=f-g
    chosen=np.where(miss[:,None,None],f,g)
    opposite=np.where(miss[:,None,None],g,f)
    random=g+miss.mean()*d
    arms=dict(GG=g,GF=f,Gate=chosen,Reverse=opposite,RandomRate=random,SpreadG=w)
    np.testing.assert_array_equal(chosen+opposite,g+f)
    np.testing.assert_allclose((chosen-random).mean(0),((miss-miss.mean())[:,None,None]*d).mean(0),atol=1.e-10)
    details=[]
    for name,path in arms.items():
        # Transform both recorded paths before taking the random assignment expectation.
        def outcomes(branch):
            hits=branch[:,:,0]
            return np.stack([(hits.cumsum(1)==0).sum(1),hits.sum(1)>0,
                             hits[:,5:].sum(1)>0,hits[:,5:].sum(1)],-1)
        stat=outcomes(path) if name!='RandomRate' else (1-miss.mean())*outcomes(g)+miss.mean()*outcomes(f)
        details.append(dict(split=sp,seed=seed,method=name,missed_before=stat[:,0].mean(),
             hit5_pct=100*(~miss).mean(),hit20_pct=100*stat[:,1].mean(),
             discovered_after_miss_pct=100*stat[miss,2].mean(),repeat_after_hit=stat[~miss,3].mean(),
             return_after_miss=stat[miss,3].mean(),elapsed_full_s=sum(v['times'][['GG','GF','SpreadG'].index(name)]
             for v in runs) if name in ('GG','GF','SpreadG') else 'derived'))
    return arms,miss,summary,details,np.stack((ratio,clip[fm>0].astype(float)))

def endpoint(v):
    return np.stack([v[...,0].sum(-1),v[...,1].mean(-1),v[...,2].mean(-1)],axis=-1)

def bootstrap(data,miss,sp):
    # Count weights for shared task indices, optionally crossed with resampled policies.
    n,t=miss.shape
    rng=np.random.default_rng([EVAL['E20'],2020,SPLITS.index(sp)])
    names=('GG','GF','Gate','SpreadG')
    packed=np.concatenate([*(data[m] for m in names),miss[...,None]],-1)
    temp=packed.transpose(1,0,2).reshape(t,-1)
    pieces=[]
    for _ in range(50):
        counts=np.zeros((100,t))
        idx=rng.integers(t,size=(100,t))
        np.add.at(counts,(np.arange(100)[:,None],idx),1.)
        means=(counts@temp/t).reshape(100,n,-1)
        g,f,rule,w,prop=np.split(means,[3,6,9,12],axis=-1)
        random=g+prop*(f-g)
        contrasts=np.stack([rule-b for b in (random,g,f,w)],axis=2)
        seed=rng.integers(n,size=(100,n))
        cross=contrasts[np.arange(100)[:,None],seed].mean(1)
        pieces.append(np.stack([cross,contrasts.mean(1)],axis=-1))
    return np.quantile(np.concatenate(pieces),[.025,.975],axis=0)

def decide(contrasts,summary):
    d={(r['split'],r['base'],r['metric']):r for r in contrasts}
    def get(sp,m,key='R'):return d[sp,m,key]
    def rise(base,threshold):
        r=get('OOD',base)
        return r['delta']>=threshold and r['low']>0 and sum(r['s'+str(s)]>0 for s in SEEDS['E20'])>=4 and get('ID',base)['delta']>=-.5
    def safety(bases):
        return all(get(sp,m,k)['delta']<=1 for m in bases for sp in SPLITS for k in ('C','V_pp'))
    safe=safety(['RandomRate','GG','GF'])
    support=rise('RandomRate',.5) and all(get('OOD',m)['delta']>0 for m in ('GG','GF')) and safe
    reject=get('OOD','RandomRate')['high']<.5
    spread_ok=all(.9<=r['ratio_median']<=1.1 and r['clip_pct']<=10 and r['invalid']==0 for r in summary)
    secondary='sequential test not entered'
    if support:
        if not spread_ok:secondary='variance contrast on hold'
        elif rise('SpreadG',.25) and safety(['SpreadG']):secondary='supported'
        elif get('OOD','SpreadG')['high']<.25:secondary='0.25 gain rejected'
        else:secondary='on hold'
    return {'conditional selection':'supported' if support else ('0.5 gain rejected' if reject else 'on hold'),
            'safety criterion':'met' if safe else 'not met','variance check':'passed' if spread_ok else 'on hold','FM added value':secondary}

def main():
    validate_replay()
    files,curves,contrasts,checks,details={},[],[],[],[]
    pooled=[]
    for sp in SPLITS:
        ms,values,diags=[],{},[]
        for s in SEEDS['E20']:
            arms,miss,summary,rows,diagnostic=per_seed(s,sp,files)
            ms.append(miss); diags.append(diagnostic); checks.append(summary); details.extend(rows)
            for name,x in arms.items():
                values.setdefault(name,[]).append(endpoint(x))
                add(curves,sp,name,s,curve(x))
        ms=np.stack(ms)
        values={k:np.stack(v) for k,v in values.items()}
        ratio,clip=np.concatenate(diags,axis=1)
        subset=[r for r in checks if r['split']==sp]
        pooled.append(dict(split=sp,seed='pooled',missing_pct=100*ms.mean(),scale='—',
             ratio_median=np.median(ratio),clip_pct=clip.mean()*100,invalid=sum(r['invalid'] for r in subset),
             act_spread='—',act_fm='—',spread_n=sum(r['spread_n'] for r in subset)))
        q=bootstrap(values,ms,sp)
        for i,base in enumerate(('RandomRate','GG','GF','SpreadG')):
            delta=(values['Gate']-values[base]).mean(1)
            for j,metric in enumerate(('R','C','V_pp')):
                lo,hi=q[:,i,j]
                contrasts.append(dict(split=sp,arm='Gate',base=base,metric=metric,delta=delta[:,j].mean(),
                      low=lo[0],high=hi[0],task_lo=lo[1],task_hi=hi[1],
                      **{f's{s}':v for s,v in zip(SEEDS['E20'],delta[:,j])}))
    table(ROOT/'reports/E20/discovery.csv',details)
    finish('E20',files,curves,contrasts,checks+pooled,decide(contrasts,pooled))

if __name__=='__main__':main()
