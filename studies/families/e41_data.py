"""Fixed disjoint repeat of the E40 design and replay of its training RNG."""
import numpy as np
from e40_data import cases, training, signatures, prior, SEEDS, METHODS as BASE, ES
from common import ROOT

NEW = 2026122441
DRAWS = 32
POOL = 16
# Signed digits and interactions. The first four entries alone identify the cell.
bits = 2*((np.arange(16)[:,None] >> np.arange(4)) & 1)-1
CODE = np.c_[bits,bits*np.roll(bits,1,axis=1)].astype('f')
RAW = np.eye(16,dtype='f')
EST = ('Point','Gaussian','GMM4','FM','CrossFM','Categorical','GAlign','GNCE','FAlign','FNCE','GObs','GMem','GBoth','FObs','FMem','FBoth')
CODES = {'Raw':RAW, 'Z':CODE}
EXTRAS = ('Random','RewardAE','Memory','PosteriorDraw','ZMLP')
def variants(name):
    if name=='Point':
        return ('',)
    if name in ('Gaussian','GMM4','FM','CrossFM','Categorical'):
        return ('','Mean') + (('Moment','Projected','Compatible') if name=='FM' else ())
    return ('',)
NEW_METHODS = EXTRAS + tuple(s+n+v for s in CODES for n in EST
                           if n!='Categorical' or s=='Raw' for v in variants(n))
METHODS = BASE+NEW_METHODS


def replay(seed):
    test,rule = cases()
    x,r,hit,label = training(seed,test[0],rule)
    rng = np.random.default_rng(seed)
    rng.integers(3,size=35000)
    rng.integers(16,size=(35000,8))
    w = prior(r)
    goal = (rng.random((len(x),1))*w.sum(1,keepdims=True)>=w.cumsum(1)).sum(1)
    found = (x==goal[:,None]) & (rng.random(x.shape)<np.where(r==2,.6,1)[:,None])
    assert np.array_equal(found,hit)
    with np.load(ROOT/f'raw/E40-{seed}.npz') as z:
        for k,v in zip(('train_x','train_rule','hit'),(x,r,hit)):
            assert np.array_equal(z[k],v)
    return x,r,hit,label,goal


def benchmarks():
    old,r = cases()
    excluded = set(signatures(old[0],r))
    for seed in SEEDS:
        x,rr,*_ = replay(seed)
        excluded.update(signatures(x,rr))
    g = np.random.default_rng(NEW)
    histories = []
    for k in range(3):
        # Generate each orbit once, then randomize the same two visit orders as E40.
        seen = set()
        for _ in range(10000):
            if k==0:
                a = np.r_[g.choice(8,6,False),8+g.choice(8,2,False)]
            elif k==1:
                a = np.r_[g.choice(4,3,False),4+g.integers(4),8+g.integers(4),12+g.choice(4,3,False)]
            else:
                a = np.repeat(4*np.arange(4)+g.integers(4,size=4),[3,1,1,3])
            key = tuple(sorted(a))
            if key in seen:
                continue
            seen.add(key)
            pair = signatures(np.stack([a,a^8]),np.array([k,k]))
            if any(sig in excluded for sig in pair):
                continue
            g.shuffle(a)
            histories.extend([a,a^8])
            if len(histories)==128*(k+1):
                break
        assert len(histories)==128*(k+1),(k,len(histories),len(seen))
    x = np.stack(histories)
    rn = np.repeat(np.arange(3),128)
    assert len(set(signatures(x,rn))-excluded)==384
    order = np.argsort(x[::2]//8!=g.integers(2,size=(192,1)),axis=1,kind='stable')
    b = np.take_along_axis(x[::2],order,axis=1)
    ood = np.stack((b,b^8),1).reshape(-1,8)
    tests = np.concatenate([old,np.stack([x,ood])],axis=1)
    assert np.array_equal(np.sort(tests[0]),np.sort(tests[1]))
    assert np.array_equal(tests[:,::2]^8,tests[:,1::2])
    return tests,np.r_[r,rn]


if __name__=='__main__':
    print(benchmarks()[0].shape,len(METHODS),METHODS)
