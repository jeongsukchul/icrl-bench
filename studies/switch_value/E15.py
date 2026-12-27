"""E15. One potion intervention followed by the original policy with updated evidence."""
import sys
import jax
import jax.numpy as j
import numpy as np
from train import ROOT, METHODS, K, D, P, read, bank, net, key, materials
from common import SC, SPLITS, write, digest

EXP='E15'
B=4
assert METHODS[4:]==('axis_gaussian','axis_fm')

def design(es):
    rng=np.random.default_rng(es)
    seq=np.stack([np.r_[np.concatenate([rng.permutation(3) for _ in range(3)]),rng.integers(3)] for _ in range(32)])
    grouped=np.stack([np.concatenate([row[row==x] for x in rng.permutation(3)]) for row in seq])
    np.testing.assert_array_equal(np.sort(seq),np.sort(grouped))
    return seq.astype('i'),grouped.astype('i')

@jax.jit
def run(p,d,mem,order,eps,alt):
    truth=j.tile(j.arange(48),B)
    group=j.repeat(j.arange(B),48)
    idx0=j.tile(d['init'][-1],B)
    assert idx0.shape==(B*48,)
    def step(idx,k):
        axis=order[group,k]
        m=j.where(k==5,alt,4)
        w=jax.tree.map(lambda a:a[m],p)
        z=mem[m,group,idx,axis]
        x=j.concatenate((jax.nn.one_hot(axis,3),j.full((B*48,1),k/K)),1)
        logits=net.apply(w,x,z,j.ones((B*48,P),bool))[0]
        act=(logits+eps[k,group]).argmax(-1)
        outcome=d['t'][truth,axis,act]
        r=d['r'][truth,axis,act]
        nxt=d['nxt'][idx,axis,act,outcome]
        good=(nxt>=0)&d['mask'][nxt,truth]&j.isfinite(logits).all(-1)
        return nxt,j.stack([r,act,outcome,idx,good])
    return jax.lax.scan(step,idx0,j.arange(K))[1].transpose(1,2,0)

def main(seed):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    folder=ROOT/'out'/str(seed)
    assert (folder/'trained').is_file()
    d=materials()
    p=read(folder/'ppo200.msgpack')
    q=read(folder/'est.msgpack')
    params=tuple(q[str(i)] for i in range(3))
    for sp in SPLITS:
        es=SC[EXP][-1]-100*(sp=='dev')
        order=design(es)[int(sp=='OOD')]
        a,b=jax.random.split(key(es+12))
        noise=jax.random.normal(a,(32,P,D))
        eps=jax.random.gumbel(b,(K,32,6))
        aa=seed==42 and sp=='dev'
        chunks=[]
        for i in range(0,32,B):
            sl=slice(i,i+B)
            mem=bank(params,d['cond'],noise[sl])
            def eval_one(alt):
                return np.asarray(run(p,d,mem,j.asarray(order[sl]),eps[:,sl],j.int32(alt)))
            base=eval_one(4)
            if aa:
                np.testing.assert_array_equal(base,eval_one(4))
            branch=eval_one(5)
            np.testing.assert_array_equal(base[...,:5],branch[...,:5])
            chunks.append(np.stack((base,branch)))
        r,act,outcome,idx,ok=np.concatenate(chunks,axis=2).transpose(1,0,2,3)
        assert ok.all() and np.unique(idx[:,:,0]).size==1
        write(EXP,seed,sp,r,np.full(r.shape,2),dict(base=digest(folder/'ppo200.msgpack'),
              estimator=digest(folder/'est.msgpack'),aa=aa,code=digest(__file__)),action=act,outcome=outcome,
              index=idx,world=np.tile(np.arange(48),32),order=order,noise=noise,gumbel=eps)
if __name__=='__main__':
    main(int(sys.argv[1]))
