"""Fresh Alchemy paired rollouts under the frozen E15 policies."""
import sys
from paths import A, ROOT, S, ES, SPLITS, raw, save, sha
sys.path.insert(0,str(S))
import E15 as engine
import numpy as np
import jax

def run(seed):
    assert len(jax.devices())==1 and jax.default_backend()=='gpu'
    es=ES['E17']
    root=engine.ROOT/'out'/str(seed)
    p=engine.read(root/'ppo200.msgpack')
    q=engine.read(root/'est.msgpack')
    d=engine.materials()
    params=tuple(q[str(i)] for i in range(3))
    ns,gs=jax.random.split(engine.key(es+12))
    noise=jax.random.normal(ns,(32,engine.P,engine.D))
    eps=jax.random.gumbel(gs,(10,32,6))
    for sp,order in zip(SPLITS,engine.design(es)):
        dest=raw('E17',seed,sp)
        if dest.exists():
            with np.load(dest) as z: assert z['source']==sha(__file__) and z['eval_seed']==es
            continue
        chunks=[]
        for i in range(0,32,engine.B):
            sl=slice(i,i+engine.B)
            mem=engine.bank(params,d['cond'],noise[sl])
            def branch(alt):
                return np.asarray(engine.run(p,d,mem,order[sl],eps[:,sl],engine.j.int32(alt)))
            base=branch(4)
            if i==0:np.testing.assert_array_equal(base,branch(4))
            alt=branch(5)
            np.testing.assert_array_equal(base[...,:5],alt[...,:5])
            chunks.append(np.stack([base,alt]))
        r,a,o,idx,valid=np.concatenate(chunks,axis=2).transpose(1,0,2,3)
        assert valid.all() and r.shape==(2,1536,10)
        save(dest,r=r,action=a.astype(int),outcome=o.astype(int),index=idx.astype(int),order=order,
             seed=seed,split=sp,eval_seed=es,noise=noise,gumbel=eps,world=np.tile(np.arange(48),32),
             source=sha(__file__),engine=sha(engine.__file__),policy=sha(root/'ppo200.msgpack'),estimator=sha(root/'est.msgpack'))
        print('saved',dest,flush=True)

if __name__=='__main__': run(int(sys.argv[1]))
