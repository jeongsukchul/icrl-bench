"""Axis-G policy is fixed. Only the latent sampler may change on episodes 6..10."""
from common import *
import sys
os.environ['ROOT']=str(ROOT.parent/'alchemy_e11_1217')
sys.path.extend([str(REPO/'studies/alchemy'),str(ROOT.parent/'alchemy_p9_1216')])
import jax
import jax.numpy as j
from train import ROOT as TRAINED, METHODS, K, D, P, read, bank, net, key, materials
assert METHODS[4:]==('axis_gaussian','axis_fm')
B=4
ES=2026122427

@jax.jit
def drive(p,d,mem,order,eps,src):
    truth=j.tile(j.arange(48),B)
    group=j.repeat(j.arange(B),48)
    w=jax.tree.map(lambda a:a[4],p)
    idx0=j.tile(d['init'][-1],B)
    def step(idx,k):
        axis=order[group,k]
        z=mem[j.where(k>=5,src,4),group,idx,axis]
        x=j.concatenate((jax.nn.one_hot(axis,3),j.full((B*48,1),k/K)),1)
        logits=net.apply(w,x,z,j.ones((B*48,P),bool))[0]
        act=(logits+eps[k,group]).argmax(-1)
        outcome=d['t'][truth,axis,act]
        r=d['r'][truth,axis,act]
        nxt=d['nxt'][idx,axis,act,outcome]
        agree=(d['pi'][idx,axis]>0).sum(-1)==1
        good=(nxt>=0)&d['mask'][nxt,truth]&j.isfinite(logits).all(-1)
        return nxt,j.stack([r,act,outcome,idx,good,agree])
    return jax.lax.scan(step,idx0,j.arange(K))[1].transpose(1,2,0)

def evaluate(seed):
    rng=np.random.default_rng(ES)
    seq=np.stack([np.r_[np.concatenate([rng.permutation(3) for _ in range(3)]),rng.integers(3)] for _ in range(32)])
    grouped=np.stack([np.concatenate([row[row==x] for x in rng.permutation(3)]) for row in seq])
    np.testing.assert_array_equal(np.sort(seq),np.sort(grouped))
    folder=TRAINED/'out'/str(seed)
    assert (folder/'trained').is_file()
    d=materials()
    assert np.all(np.array(d['r']).max(-1)==15)
    p=read(folder/'ppo200.msgpack')
    q=read(folder/'est.msgpack')
    params=tuple(q[str(i)] for i in range(3))
    a,b=jax.random.split(key(ES+12))
    noise=jax.random.normal(a,(32,P,D))
    eps=jax.random.gumbel(b,(K,32,6))
    results=[[],[]]
    for i in range(0,32,B):
        sl=slice(i,i+B)
        mem=bank(params,d['cond'],noise[sl])
        for num,plan in enumerate([seq,grouped]):
            row=np.stack([np.asarray(drive(p,d,mem,j.asarray(plan[sl]),eps[:,sl],j.int32(src))) for src in [4,5]])
            np.testing.assert_array_equal(*row[...,:5])
            results[num].append(row)
    for sp,res,order in zip(SPLITS,results,[seq,grouped]):
        r,act,outcome,idx,ok,agree=np.concatenate(res,axis=2).transpose(1,0,2,3)
        assert ok.all()
        gate=(r[0,:,:5]<15).all(-1)
        save('E27',seed,sp,['GG','GF'],r,gate=gate,disagree=(agree[0,:,5]==0),action=act,
             state=idx,success=(r==15),outcome=outcome,order=order)
if __name__=='__main__':
    for s in (42,43,44):evaluate(s)
