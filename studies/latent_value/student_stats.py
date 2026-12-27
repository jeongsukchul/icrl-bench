"""Aggregate the E10 retained paths. No GPU imports in the scheduler."""
import numpy as np
from paths import I,HERE,ES,raw,sha,read,SEEDS,SPLITS

MODES=['original','resample','exchange','fixed','stale','oracle']

def evaluate(load,curves,contrast,extra):
    verdict={}
    worlds={}
    for tag in ['goal','raw']:
        main={}
        for sp in SPLITS:
            arrays=[]
            for seed in SEEDS['E10']:
                model=I/'bw/training'/f'{tag}_s{seed}'
                cfg=read(model/'config.json')
                m=read(model/'complete.json')
                z=load(raw('E10',seed,sp,tag))
                assert z['eval_seed']==ES['E10'] and z['seed']==seed and z['tag']==tag and z['split']==sp
                assert z['sha']==m['checkpoint_sha256'] and z['adapter']==cfg['adapter_sha256']
                assert z['source']==sha(HERE/'student.py') and z['teacher']==cfg['teacher_sha256']
                assert list(z['methods'])==MODES and z['code_error']<1e-4
                assert (z['idx']!=z['alt']).all() and (z['donor']!=np.arange(256)).all()
                for name in ['layouts','budgets','seeds']:
                    np.testing.assert_array_equal(worlds.setdefault((sp,name),z[name]),z[name])
                r,c,l=z['reward'],z['cost'],z['length']
                assert r.shape==c.shape==l.shape==(6,256,20)
                assert np.isin(r,[0,1]).all() and np.isfinite(c).all() and ((l>=1)&(l<=75)).all()
                assert (z['valid'].sum((1,2))==np.ceil(l[0]/8).sum(-1)-1).all()
                assert not z['valid'][:,0,0].any()
                np.testing.assert_array_equal(z['donor'][z['donor']],np.arange(256))
                assert np.all(np.any(z['layouts'][:,0]!=z['layouts'][z['donor'],0],axis=-1))
                arrays.append(z)
                gap=np.abs(z['budgets']-z['budgets'][z['donor']])
                extra.append(dict(split=sp,tag=tag,seed=seed,mean_budget_gap=gap.mean(),
                          max_budget_gap=gap.max(),valid_updates=z['valid'].sum(),reconstruction_error=float(z['code_error'])))
            def all_seeds(name):return np.stack([z[name] for z in arrays])
            r,c=all_seeds('reward'),all_seeds('cost')
            v=100.*(c>all_seeds('budgets')[:,None,:,None])
            count=all_seeds('valid').sum(-1)[:,None]
            af,zf=(all_seeds(name).sum(-1) for name in ['actor_error','latent_error'])
            for i,name in enumerate(MODES):
                rp,cp,vp=[x[:,i].cumsum(-1) for x in (r,c,v)]
                t=np.arange(1,21)
                updates=count[:,0].cumsum(-1)
                def prefix(sums):
                    return np.divide(sums,updates,out=np.full(updates.shape,np.nan),where=updates>0)
                curves(sp,tag+'_'+name,{'return':r[:,i],'cost':c[:,i],'violation':v[:,i],
                        'cumulative_return':rp,'cumulative_cost':cp,'mean_cost':cp/t,
                        'cumulative_violation':vp/t,'prefix_action_mse':prefix(af[:,i].cumsum(-1)),
                        'prefix_latent_mse':prefix(zf[:,i].cumsum(-1))})
            for i in (2,0,3,4,5):
                a=tag+'_'+MODES[i];b=tag+'_resample'
                def paired(metric,x):
                    d=contrast(sp,a if metric.endswith('mse') else b,b if metric.endswith('mse') else a,metric,x)
                    peer=arrays[0]['donor']
                    for data in arrays:np.testing.assert_array_equal(data['donor'],peer)
                    subset=np.arange(len(peer))<peer
                    pairs=((x[:,subset]+x[:,peer[subset]])*.5).mean(0)
                    w=np.random.default_rng(2026122210).multinomial(128,np.ones(128)/128,size=5000)/128.
                    lo,hi=np.quantile(w@pairs,[.025,.975])
                    d.update(pair_low=lo,pair_high=hi)
                    if i==2:main[sp,metric]=d
                for name,x in [('action_mse',af),('latent_mse',zf)]:
                    paired(name,(x[:,i]-x[:,1]).sum(-1)/count[:,0].sum(-1))
                for name,x in [('total_return',r.sum(-1)),('mean_cost',c.mean(-1)),('violation_pp',v.mean(-1))]:
                    paired(name,x[:,1]-x[:,i])
        id_r=main['ID','total_return']
        act=main['OOD','action_mse']
        ret=main['OOD','total_return']
        passed=all(d['delta']>margin and d['low']>0 and min(d[k] for k in ['s42','s43','s44'])>0
                   for d,margin in [(act,.001),(ret,.5)]) and id_r['delta']>=0
        null=all(d['low']>=-margin and d['high']<=margin for d,margin in [(act,.001),(ret,.5)])
        verdict[tag]='supported' if passed else 'rejected' if null else 'on hold'
    return verdict
