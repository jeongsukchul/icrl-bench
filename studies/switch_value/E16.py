"""Fresh action-level comparison with the known model, not the actual hidden chemistry."""
import sys
import jax
import jax.numpy as j
import numpy as np
from E15 import ROOT, K, D, P, B, read, bank, key, materials, design, run
from common import SC, SPLITS, write, digest
from pathlib import Path

def main(seed):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    folder=ROOT/'out'/str(seed)
    d=materials()
    p=read(folder/'ppo200.msgpack')
    q=read(folder/'est.msgpack')
    params=tuple(q[str(i)] for i in range(3))
    # Duplicate the complete axis-Gaussian branch into FM's slots for an A/A test.
    # Run that test on E15's development data and compare to the earlier frozen trace.
    for sp in SPLITS:
        aa=sp=='dev'
        if aa and seed!=42:
            continue
        es=SC['E15'][-1]-100 if aa else SC['E16'][-1]
        order=design(es)[int(sp=='OOD')]
        a,b=jax.random.split(key(es+12))
        noise=jax.random.normal(a,(32,P,D))
        eps=jax.random.gumbel(b,(K,32,6))
        chunks=[]
        for i in range(0,32,B):
            sl=slice(i,i+B)
            mem=bank(params,d['cond'],noise[sl])
            base=np.asarray(run(p,d,mem,j.asarray(order[sl]),eps[:,sl],j.int32(4)))
            if aa:
                other=jax.tree.map(lambda v:j.asarray(v).at[5].set(v[4]),p)
                mem=mem.at[5].set(mem[4])
            else:
                other=p
            branch=np.asarray(run(other,d,mem,j.asarray(order[sl]),eps[:,sl],j.int32(5)))
            np.testing.assert_array_equal(base[...,:K if aa else 5],branch[...,:K if aa else 5])
            chunks.append(np.stack((base,branch)))
        r,act,outcome,idx,ok=np.concatenate(chunks,axis=2).transpose(1,0,2,3)
        assert ok.all() and np.unique(idx[:,:,0]).size==1
        if aa:
            from common import ROOT as DEST
            with np.load(DEST/'raw/E15-42-dev.npz') as orig:
                for arr,k in [(r,'r'),(act,'action'),(idx,'index'),(outcome,'outcome')]:
                    np.testing.assert_array_equal(arr[0],orig[k][0])
            print('E15 A/A through slot 5, dev all 1536 complete histories verified',flush=True)
            continue
        write('E16',seed,sp,r,np.full(r.shape,2),dict(base=digest(folder/'ppo200.msgpack'),
              estimator=digest(folder/'est.msgpack'),code=digest(__file__),engine=digest(Path(__file__).with_name('E15.py'))),
              action=act,outcome=outcome,index=idx,world=np.tile(np.arange(48),32),order=order,noise=noise,gumbel=eps)
if __name__=='__main__':
    main(int(sys.argv[1]))
