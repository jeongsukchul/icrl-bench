"""No new rollouts. Recombine entire matched E18 branches exactly once at episode 5.

All contrasts here are post hoc. Each random baseline is its exact expectation
over a permutation of the same decisions within one seed and prefix.
"""
import numpy as np
from audit_transfer import raw, SEEDS, SPLITS, save, rows


def components(s,split,first):
    i=0 if first=='G' else 2
    with np.load(raw('E18',s,split)) as z:
        assert z['cut']==5 and list(z['methods'])==['GG','GF','FG','FF']
        r,c,l=(z[k][i:i+2].astype(float) for k in ('reward','cost','length'))
        b=z['budgets']
        np.testing.assert_array_equal(z['proposals'][i,:,:6],z['proposals'][i+1,:,:6])
    for a in (r,c,l):
        np.testing.assert_array_equal(a[0,:,:5],a[1,:,:5])
    seen=r[0,:,:5].any(1)
    return np.stack([r,c,100.*(c>b[None,:,None])],axis=-1),seen


def recombine(data,hit):
    g,f=data[:,0],data[:,1]
    def combine(w):
        return g+w[...,None,None]*(f-g)
    return dict(G=g,F=f,gate=combine(~hit),reverse=combine(hit),
                random=combine((~hit).mean(-1,keepdims=True)))


def endpoints(x):
    return np.stack((x[...,0].sum(-1),x[...,1].mean(-1),x[...,2].mean(-1)),axis=-1)


def bootstrap(x):
    # Paired crossed seed/task resampling. Recalculate the random-arm rate per resample.
    g,f,w=x
    rng=np.random.default_rng(20261218)
    our=g+(1.-w[...,None])*(f-g)
    dist=[]
    for _ in range(50):
        task=rng.integers(g.shape[1],size=(100,g.shape[1]))
        seed=rng.integers(g.shape[0],size=(100,g.shape[0]))
        ix=(seed[:,:,None],task[:,None,:])
        delta=our[ix].mean((1,2))
        mixed=g[ix].mean(2)+(1.-w[ix].mean(2))[...,None]*(f-g)[ix].mean(2)
        dist.append(np.stack([delta-base for base in (g[ix].mean((1,2)),f[ix].mean((1,2)),mixed.mean(1))],1))
    return np.quantile(np.concatenate(dist),[.025,.975],axis=0)


def main():
    curves,results,ci=[],[],[]
    for sp in SPLITS:
        for first in ('G','F'):
            data,seen=map(np.stack,zip(*(components(s,sp,first) for s in SEEDS['E18'])))
            arms=recombine(data,seen)
            ends={m:endpoints(x) for m,x in arms.items()}
            for name,v in arms.items():
                key=first+'_'+name
                for k in range(20):
                    c=v[:,:,:k+1]
                    fields=dict(reward=c[:,:,-1,0],cost=c[:,:,-1,1],violation=c[:,:,-1,2],
                              cumulative_return=c[...,0].sum(-1),cumulative_cost=c[...,1].sum(-1),
                              mean_cost=c[...,1].mean(-1),cumulative_violation=c[...,2].mean(-1))
                    curves.extend(dict(k=k+1,**row) for row in rows('E18',sp,key,fields))
                results.extend(rows('E18',sp,key,dict(zip(('R','C','V'),ends[name].transpose(2,0,1)))))
            q=bootstrap((ends['G'],ends['F'],seen))
            for i,name in enumerate(('G','F','random')):
                for j,label in enumerate(('R','C','V')):
                    d=(ends['gate']-ends[name])[...,j].mean(1)
                    ci.append(dict(split=sp,prefix=first,baseline=name,metric=label,delta=d.mean(),
                                   lo=q[0,i,j],hi=q[1,i,j],**{f's{s}':y for s,y in zip(SEEDS['E18'],d)}))
    save('gate_episodes.csv',curves)
    save('gate_endpoints.csv',results)
    save('gate_contrasts.csv',ci)


if __name__=='__main__':
    main()
