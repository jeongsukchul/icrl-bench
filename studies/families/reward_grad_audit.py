"""CPU post hoc gradients at frozen E123 checkpoints. No parameter updates."""
import json
import numpy as np
import jax
import jax.numpy as j
from reward_fit import PLAN,load_model,modeldir,Read,encode,out,SEEDS,net,key
from reward_audit import data

def gradient_fn(e,m):
    est=net(e,m)
    def groups(p,x,mask,y,key_):
        h=encode(p['estmem'],x)
        w=p['est']['params']
        q=j.broadcast_to(w['query'],(len(x),4,32))
        a=Read().apply({'params':w['read']},q,h,mask)
        if m=='Gaussian':
            u=j.ones((len(x),1,y.shape[-1]+1))@w['inp']['kernel']+w['inp']['bias']
            v=Read().apply({'params':w['velocity']},u,a,j.ones(a.shape[:2],bool))
            pred=v[:,0]@w['out']['kernel']+w['out']['bias']
            mu,ls=j.split(pred[:,1:],2,axis=-1)
            ls=ls.clip(-4,1)
            values=ls+.5*j.square((mu-y)*j.exp(-ls))
        else:
            k,r=jax.random.split(key_)
            t=jax.random.uniform(k,(len(x),1,1))
            eps=jax.random.normal(r,(len(x),1,y.shape[-1]))
            target=y[:,None,:]-eps
            velocity=est.apply(p['est'],a,eps+t*target,t,method=est.flow)
            values=j.square(velocity-target)[:,0,:]
        goal=j.arange(y.shape[-1])==3 if e==81 else j.arange(y.shape[-1])<2
        return j.stack([(values*goal).mean(),(values*~goal).mean()])

    @jax.jit
    def audit(p,x,mask,y,key_):
        loss,back=jax.vjp(lambda w:groups(w,x,mask,y,key_),p)
        def shared(v):
            g=back(v)[0]
            parts=(g['estmem'],g['est']['params']['read'],g['est']['params']['query'])
            return j.concatenate([a.flatten() for a in jax.tree.leaves(parts)])
        a,b=map(shared,j.eye(2))
        n1,n2=j.linalg.norm(a),j.linalg.norm(b)
        ref=est.apply(p['est'],encode(p['estmem'],x),mask,key_,target=y)
        return j.stack([n1,n2,j.dot(a,b)/j.maximum(1.e-12,n1*n2),loss.sum(),ref])
    return audit

def main():
    assert jax.default_backend()=='cpu'
    rows=[]
    for e,task in [(81,'HiddenRoute'),(80,'DarkPoint')]:
        fns={m:gradient_fn(e,m) for m in ['Gaussian','FM']}
        for s in SEEDS:
            x,_,_,z,lo,end=data(e,s)
            # Fixed independent audit batches under the training sampler. Reuse across checkpoints.
            rng=np.random.default_rng([s,123,20])
            idx=rng.integers(len(x),size=(16,64))
            ts=rng.integers(lo[idx],end[idx])
            for m,fn in fns.items():
                for k in (500,1000,1500,2000):
                    file=modeldir(123,s)/(task+m+(str(k) if k<2000 else '')+'.msgpack')
                    p=load_model(file,PLAN)
                    vals=[]
                    for i,(ids,t) in enumerate(zip(idx,ts)):
                        mask=np.arange(x.shape[1])<t[:,None]
                        # The read is permutation-invariant over completed tokens with time features.
                        a=np.where(mask[:,:,None],x[ids],0.)
                        res=np.asarray(fn(p,a,mask,z[ids],key(s,80000+i)))
                        np.testing.assert_allclose(res[-1],res[-2],rtol=3e-5,atol=3e-5)
                        vals.append(res[:3])
                    a,b,c=np.array(vals).T
                    row=dict(task=task,seed=s,method=m,step=k,goal=float(np.median(a)),other=float(np.median(b)),ratio=float(np.median(b/a)),cos=float(np.median(c)),batches=np.array(vals).tolist())
                    rows.append(row)
                    (out(123)/'audit'/'grad.json').write_text(json.dumps(rows,indent=1))
                    print(task,s,m,k,round(row['ratio'],2),round(row['cos'],2),flush=True)

if __name__=='__main__':main()
