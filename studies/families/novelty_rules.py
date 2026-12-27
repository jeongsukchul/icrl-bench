"""Exogenous zero-reward queries and exact feasible-label randomization."""
import itertools
import numpy as np

KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
N=2048

def histories(d):
    t=5*d
    paths=[]; acts=[]
    for split in range(2):
        g=np.random.default_rng([2040300367,d,split])
        x=np.zeros((N,t+1,2),np.int32)
        if split:x[:,0]=g.integers(d,size=(N,2))
        a=g.integers(5,size=(N,t),dtype=np.int32)
        for j in range(t):x[:,j+1]=np.clip(x[:,j]+MOVES[a[:,j]],0,d-1)
        paths.append(x);acts.append(a)
    return dict(pos=np.stack(paths),act=np.stack(acts))

def masks(pos,d):
    x=pos.reshape(-1,5*d+1,2)
    end=x[:,-1,None]+MOVES[None,:4]
    free=((end>=0)&(end<d)).all(2)&(end!=x[:,-2,None]).any(2)
    visited=(end[:,:,None]==x[:,None,1:]).all(3).any(2)
    return free,free&~visited

def scores(logits,pos,d):
    v=logits.reshape(-1,5).astype(float)
    prob=np.exp(v-v.max(1,keepdims=True))
    prob/=prob.sum(1,keepdims=True)
    free,fresh=masks(pos,d)
    one=(prob[:,:4]*fresh).sum(1)
    def cover(p):return 100*(1-(1-p)**8)
    perm=np.zeros(len(v))
    # Every subset of k feasible labels has equal multiplicity in the permutation group.
    for n in range(1,5):
        for k in range(1,n+1):
            take=(free.sum(1)==n)&(fresh.sum(1)==k)
            if not take.any():continue
            p=prob[take,:4][free[take]].reshape(-1,n)
            perm[take]=np.mean([cover(p[:,j].sum(1)) for j in itertools.combinations(range(n),k)],0)
    eligible=(fresh.any(1)&(fresh.sum(1)<free.sum(1)))
    np.testing.assert_allclose(perm[~eligible],cover(one[~eligible]),atol=1e-10)
    return {k:a.reshape(2,N) for k,a in dict(cover8=cover(one),perm8=perm,one=100*one,
        gain=cover(one)-perm,eligible=100.*eligible).items()}

def verdict(stats):
    h=stats['Hard']
    def stage(keys):
        o=[h['OOD'][k] for k in keys]
        i=[h['ID'][k] for k in keys]
        if min(v['hi'] for v in o)<2 or min(v['hi'] for v in i)<-1:return 'below practical size'
        if min(v['mean'] for v in i)>=-1 and all(v['mean']>=2 and min(v['lo'],*v['seeds'])>0 for v in o):return 'supported'
        return 'on hold'
    x=stage(['FM8/gain'])
    y=stage(['FM8-Uniform/cover8','FM8-Point/cover8']) if x=='supported' else 'test not entered'
    return f'FM8 unvisited-direction information {x} · candidate-inclusion advantage over uniform and Point {y}'
