"""E52. Success is observed at submission. Cache by public deficient axis only."""
import sys
import jax
import jax.numpy as j
import numpy as np
from common import write,note
from alchemy_pair import read,materials,net,key,TRAINED
from train import HEADS,P,D,NF
from reuse_spec import *

E='E52'
N,K,H=DIM[E]
ARMS=METHODS+('FMFixedNoise','GaussianFixedNoise')

def tapes():
    rng=np.random.default_rng(ES[E])
    seq=np.stack([np.r_[np.concatenate([rng.permutation(3) for _ in range(3)]),rng.integers(3)] for _ in range(32)])
    grouped=np.stack([np.concatenate([row[row==x] for x in rng.permutation(3)]) for row in seq])
    np.testing.assert_array_equal(np.sort(seq),np.sort(grouped))
    a,b=jax.random.split(key(ES[E]+12))
    return (seq,grouped),jax.random.normal(a,(K+3,32,P,D)),jax.random.gumbel(b,(K,32,6))

def build(index):
    model=HEADS[index]
    @jax.jit
    def drive(w,head,d,order,noise,gumbel):
        truth=j.tile(j.arange(48),32)
        group=j.repeat(j.arange(32),48)
        rows=j.arange(N)
        def run(mode):
            def step(carry,k):
                idx,first,cache,tape=carry
                axis=order[group,k]
                old=first[rows,axis]
                seen=old<k
                pick=j.where(mode==5,0,j.where(seen&(mode==1),old,j.where(seen&(mode==2),K+axis,k)))
                eps=noise[pick,group]
                cond=d['cond'][idx,axis]
                if index==0:
                    z=j.broadcast_to(model.apply(head,cond)[:,None],eps.shape)
                elif index==1:
                    mu,sd=model.apply(head,cond)
                    z=mu[:,None]+sd[:,None]*eps
                else:
                    x=j.broadcast_to(cond[:,None],eps.shape[:-1]+(51,))
                    z=jax.lax.fori_loop(0,NF,lambda t,y:y+model.apply(head,y,t/NF,x)/NF,eps)
                z=j.where((seen&(mode==3))[:,None,None],cache[rows,axis],z)
                x=j.concatenate([jax.nn.one_hot(axis,3),j.full((N,1),k/K)],1)
                logits=net.apply(w,x,z,j.ones((N,P),bool))[0]
                a=j.where(seen&(mode==4),tape[rows,axis],(logits+gumbel[k,group]).argmax(-1))
                outcome=d['t'][truth,axis,a]
                r=d['r'][truth,axis,a]
                nxt=d['nxt'][idx,axis,a,outcome]
                good=(nxt>=0)&d['mask'][nxt,truth]&j.isfinite(logits).all(-1)&j.isfinite(z).all((1,2))
                update=(r==15)&~seen
                first=first.at[rows,axis].set(j.where(update,k,old))
                tape=tape.at[rows,axis].set(j.where(update,a,tape[rows,axis]))
                cache=cache.at[rows,axis].set(j.where(update[:,None,None],z,cache[rows,axis]))
                return (nxt,first,cache,tape),dict(reward=r,action=a,outcome=outcome,state=idx,
                       valid=good,previous=old,pick=pick,z=z)
            init=(j.tile(d['init'][-1],32),j.full((N,3),K),j.zeros((N,3,P,D)),j.zeros((N,3),j.int32))
            return jax.lax.scan(step,init,j.arange(K))[1]
        return jax.lax.map(run,j.arange(1 if index==0 else 6))
    return drive

def evaluate(s):
    assert jax.devices()[0].platform=='gpu'
    folder=TRAINED/'out'/str(s)
    assert (folder/'trained').exists()
    plans,noise,gumbel=tapes()
    d=materials()
    assert np.all(np.array(d['r']).max(-1)==15)
    p=read(folder/'ppo200.msgpack')
    q=read(folder/'est.msgpack')
    bundles=[{},{}]
    for i,fam in enumerate(('Point','Gaussian','FM')):
        drive=build(i)
        w=jax.tree.map(lambda a:a[3+i],p)
        head=jax.tree.map(lambda a:a[1],q[str(i)])
        for plan,store in zip(plans,bundles):
            result=drive(w,head,d,j.asarray(plan),noise,gumbel)
            assert np.all(result.pop('valid'))
            z=result.pop('z')
            names=labels(fam)+(() if i==0 else (fam+'FixedNoise',))
            for b,name in enumerate(names):
                item={k:np.asarray(v[b]).T for k,v in result.items()}
                if name.endswith('Z'):
                    ix=item['previous']
                    keep=j.asarray(ix<K)
                    ref=z[b,j.minimum(j.asarray(ix),K-1),j.arange(N)[:,None]]
                    assert bool(j.all((ref==z[b].swapaxes(0,1))|~keep[:,:,None,None]))
                item['token']=np.asarray(z[b,:,:,0,:]).swapaxes(0,1)
                store[name]=item
        note(s,fam,'checked')
    for sp,order,store in zip(SPLITS,plans,bundles):
        block={k:np.stack([store[name][k] for name in ARMS]) for k in store['Point']}
        write(raw(E,s,sp,'Axis'),**block,success=block['reward']==15,methods=ARMS,order=order,
              seed=s,split=sp,case='Axis',eval_seed=ES[E],hashes=hashes(E,s),
              noise=np.asarray(noise),gumbel=np.asarray(gumbel))
        note(s,sp,'saved')

if __name__=='__main__':evaluate(int(sys.argv[1]))
