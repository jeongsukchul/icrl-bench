"""Matched residual interventions, recorded first observations only."""
import sys
import numpy as np
from flax.serialization import msgpack_restore
from paths import I,sha,raw,save,SEEDS,SPLITS

ARMS=('original','rotate','sign','donor')
FIELDS=('action_mse','valid','displacement','rejection','length_error','action_change')

def rotate(r,x,free,rng):
    out=r.copy()
    rejected=0
    for _ in range(4):
        i,k=rng.permutation(32).reshape(2,-1)
        u,v=out[:,i],out[:,k]
        angle=rng.uniform(-np.pi,np.pi,u.shape)
        c,s=np.cos(angle),np.sin(angle)
        a,b=c*u-s*v,s*u+c*v
        ok=free[:,i]&free[:,k]&(abs(x[:,i]+a)<1-1e-7)&(abs(x[:,k]+b)<1-1e-7)
        rejected=rejected+(~ok).mean(-1)
        out[:,i]=np.where(ok,a,u)
        out[:,k]=np.where(ok,b,v)
    return out,rejected/4

def variants(r,x,free,rng):
    yield r,np.zeros(len(r))
    for _ in range(8):
        yield rotate(r,x,free,rng)
    for _ in range(8):
        ok=free&(np.abs(x-r)<1-1e-7)
        yield np.where(ok&(rng.random(r.shape)<.5),-r,r), (~ok).mean(-1)
    # Cyclic derangement along the task dimension only. Keep the recipient's clipped coordinates.
    for offset in rng.choice(np.arange(1,256),8,replace=False):
        v=np.roll(r.reshape(4,256,5,32),offset,axis=1).reshape(-1,32)*free
        target=np.linalg.norm(r*free,axis=1)
        unit=v/np.maximum(1e-14,np.linalg.norm(v,axis=1,keepdims=True))
        candidate=np.where(free,unit*target[:,None],r)
        ok=(((abs(candidate+x)<1-1e-7)|~free).all(1)&(np.linalg.norm(v,axis=1)>1e-10))
        yield np.where(ok[:,None],candidate,r), (~ok).astype(float)

def score(actor,obs,z,truth,rng):
    x=truth.astype(float)
    free=abs(z)<1.
    r=z-x
    base=actor(obs,truth)
    orig=actor(obs,z)
    rows=[]
    for i,(v,rejection) in enumerate(variants(r,x,free,rng)):
        test=x+v
        error=abs(np.linalg.norm(v,axis=1)-np.linalg.norm(r,axis=1))
        assert error.max()<1e-7 and np.all(abs(test)<=1+1e-12)
        np.testing.assert_array_equal(test[~free],z[~free])
        assert (abs(test[free])<1).all()
        actions=actor(obs,test.astype(np.float32))
        displacement=((v-r)**2).sum(-1)
        valid=np.ones(len(v),bool) if i==0 else displacement>1e-12
        rows.append(np.stack([np.square(actions-base).mean(-1),valid,displacement,rejection,
                            error,np.square(actions-orig).mean(-1)],1))
    return np.asarray(rows).reshape(25,4,256,5,len(FIELDS))

def run(seed,sp):
    f=raw('E09',seed,sp)
    src=I/'estimator/inputs'/f'goal_s{seed}'/'policy.msgpack'
    params=msgpack_restore(src.read_bytes())['actor']['params']
    def actor(obs,z):
        a=np.concatenate([obs,z],-1)
        for i in range(3):
            layer=params[f'Dense_{i}']
            a=np.tanh(a@layer['kernel']+layer['bias'])
        return a
    with np.load(f) as data:
        assert data['teacher']==sha(src) and data['checks'].max()<=.01
        codes=data['codes'][:,:,:,-5:].reshape(2,-1,32)
        obs=data['obs'][:,:,-5:].reshape(-1,26)
        truth=np.broadcast_to(data['truth'][None,:,None],(4,256,5,32)).reshape(-1,32)
    values=np.stack([score(actor,obs,z,truth,np.random.default_rng([2026122209,seed,SPLITS.index(sp)])) for z in codes])
    assert np.isfinite(values).all()
    save(raw('E09',seed,sp,'scores'),values=values,fields=FIELDS,arms=ARMS,seed=seed,split=sp,
         source=sha(__file__),input_sha=sha(f))
    print('verified',seed,sp,flush=True)
if __name__=='__main__':
    for seed in map(int,sys.argv[1:]):
        for sp in SPLITS:run(seed,sp)
