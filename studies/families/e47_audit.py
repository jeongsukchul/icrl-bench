"""Check the original raw arrays independently of the metrics logger."""
import numpy as np
import json,hashlib,csv
from pathlib import Path
from e47_report import KEYS,raw,MODES,D,EVAL,load,O,SPLIT

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def audit():
    cleaned={}
    for a,s in KEYS:
        y,b,env=load(a,s)
        with np.load(raw(a,s)) as v, np.load(D.parents[0]/f'models/E47/{a}-{s}.npz') as params:
            for name in params.files:
                if name.endswith('_sha'):
                    assert params[name]==digest(D.parent/'models/E46'/(name[:-4]+'.pt'))
            for gi,ek in enumerate(EVAL):
                for si,split in enumerate(SPLIT):
                    x=slice(gi*64+32*si,gi*64+32*si+32)
                    rng=np.random.default_rng([ek,si,32])
                    lo,hi=(.55,.88) if si==0 else (.94,1.16)
                    xy=rng.uniform(lo,hi,(32,2)).astype('f')
                    rng.random((32,4))
                    cfg=json.loads((D.parents[2]/'experiment_c/config.json').read_text())['cfg']
                    if cfg.get('balanced_pairs'):rng.permutation(32)
                    np.testing.assert_allclose(v['goals'][x,0],xy)
                    np.testing.assert_allclose(v['budget'][x],rng.uniform(10,50,32).astype('f'))
            for si,split in enumerate(SPLIT):
                for mi,m in enumerate(MODES):
                    t=y[mi].reshape(5,2,32,4,20,6)[:,si]
                    costs=t[...,1].reshape(640,20)
                    B=np.repeat(b.reshape(5,2,32)[:,si],4)
                    r=t[...,0].reshape(640,20)
                    assert np.isfinite(costs).all() and (B>=10).all()
                    cleaned[(a,m,s,split)]=(r,costs,(costs>B[:,None]))
    n=0
    with (O/'by_seed.csv').open() as f:
        for row in csv.DictReader(f):
            r,c,v=cleaned[(row['arm'],row['method'],int(row['seed']),row['split'])]
            k=int(row['episode'])
            ref=dict(cumulative_return=r[:,:k].sum()/640,cumulative_cost=c[:,:k].sum()/640,
                     mean_cost=c[:,:k].mean(),cumulative_violation=v[:,:k].mean()*100,
                     violation=v[:,k-1].mean()*100,cost=c[:,k-1].mean())
            ref['return']=r[:,k-1].mean()
            np.testing.assert_allclose([float(row[key]) for key in ref],list(ref.values()),atol=1.e-10,rtol=1.e-10)
            n+=1
    assert n==3600
    print('Verified',len(KEYS),'snapshots, maps, seeds, original budgets, E46 hashes and',n,'metric rows.')
if __name__=='__main__':audit()
