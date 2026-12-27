"""Verify all E20 trial summaries by array indexing and rerun paired bootstrap via direct gathers."""
import numpy as np
from config_next import *
from lineage import validate_replay
from tables import read_rows

def verify():
    folder=ROOT/'reports/E20'
    contrasts=read_rows(folder/'contrasts.csv')
    rows=read_rows(folder/'curves.csv')
    ix={(d['split'],d['method'],int(d['seed']),int(d['k'])):d for d in rows if d['seed']!='mean'}
    assert len(ix)==1200
    validate_replay()
    n,nt=5,512
    completed=0
    for split_idx,sp in enumerate(SPLITS):
        keyref={}
        all_seeds=[]
        for seed in SEEDS['E20']:
            samples=[]
            for st in STREAM['E20'][sp]:
                with np.load(output('E20',seed,sp,st)) as z:
                    for k in ('noise','action_noise','layouts','budgets','seeds'):
                        ref=hashlib.sha256(z[k].tobytes()).hexdigest()
                        assert keyref.setdefault((k,st),ref)==ref
                    for k in ('reward','cost','length','chosen'):
                        np.testing.assert_array_equal(z[k][:,:,:5],np.repeat(z[k][:1,:,:5],3,axis=0))
                    np.testing.assert_array_equal(z['chosen'][0],z['proposals'][0,:,:,0])
                    np.testing.assert_array_equal(z['chosen'][1,:,5:],z['proposals'][1,:,5:,1])
                    c=z['cost'].astype(float)
                    samples.append(np.stack([z['reward'],c,100*(c>z['budgets'][:,None])],axis=3))
            data=np.concatenate(samples,axis=1)
            miss=(data[0,:,:5,0].max(1)==0)
            gate=data[miss.astype(int),np.arange(nt)]
            arms=dict(GG=data[0],GF=data[1],Gate=gate,Reverse=data[(~miss).astype(int),np.arange(nt)],SpreadG=data[2])
            rate=miss.mean()
            arms['RandomRate']=rate*arms['GF']+(1-rate)*arms['GG']
            for m,mat in arms.items():
                for k in range(1,21):
                    ds=ix[sp,m,seed,k]
                    p=mat[:,:k]
                    check=[*p[:,-1].mean(0),*p.sum(1).mean(0)[:2],*p.mean((0,1))[1:]]
                    fields=('reward','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation')
                    np.testing.assert_allclose(check,[float(ds[f]) for f in fields],atol=1e-10)
                    completed+=1
            y=data[:,:,:,0].sum(2)
            all_seeds.append(np.stack([y[0],y[1],miss],axis=-1))
        # Explicitly sample crossed indices. Same RNG as count-matrix implementation.
        seq=np.stack(all_seeds)
        rng=np.random.default_rng([EVAL['E20'],2020,split_idx])
        v=[]
        for _ in range(50):
            t=rng.integers(nt,size=(100,nt))
            s=rng.integers(n,size=(100,n))
            g,f,u=np.moveaxis(seq[s[:,:,None],t[:,None,:]],-1,0)
            v.append(((u-u.mean(2,keepdims=True))*(f-g)).mean((1,2)))
        ci=np.quantile(np.concatenate(v),[.025,.975])
        row=next(d for d in contrasts if d['split']==sp and d['base']=='RandomRate' and d['metric']=='R')
        np.testing.assert_allclose(ci,[float(row['low']),float(row['high'])],atol=1e-10)
    assert completed==1200
    store(folder/'independent.json',dict(checked=True,verified_rows=completed,bootstrap_repeats=5000,sorted_tasks=True))
    print('verified',completed,'rows and both crossed primary intervals')

if __name__=='__main__': verify()
