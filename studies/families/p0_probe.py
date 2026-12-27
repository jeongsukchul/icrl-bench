"""E145. Conditional masses on common stored prefixes. Only completed transitions."""
import sys
import numpy as np
import jax
import jax.numpy as j
from p0_spec import *
from partial_agent import Partial
from prefix_run import load_model


def bank(s,sp):
    if sp=='Train':
        path=modeldir(130,s)/'attempts.npz'
        assert digest(path)==path.with_suffix('.sha').read_text()
        with np.load(path) as f:
            assert f['protocol']==digest(out(130)/'registered.md')
            return f['x'],f['length'],digest(path)
    x=np.empty((256,20,75,14),'f')
    l=np.empty((256,20),'i')
    hashes=[]
    for k,h in enumerate(HEADS):
        path=file(147,s,'Original'+h,sp)
        hashes.append(digest(path))
        with np.load(path) as f:
            assert f['protocol']==digest(PLAN)
            x[k::4]=f['tokens'][k::4]
            l[k::4]=f['length'][k::4]
    return x,l,','.join(hashes)


def prefixes(x,l,s):
    live=np.arange(75)<l[:,:,None]
    a,b,c=x[...,-5],x[...,-4],x[...,-3]
    cross=live&(x[...,0]<.5)&(a==.5)
    gate=(cross[...,None]&(c[...,None]>0)&
          (np.abs(b[...,None]-np.array([-.6,0,.6],'f'))<=.1)).any(2)
    reached=live&((a-1)**2+np.maximum(np.abs(b)-.75,0.)**2<.115**2)
    success=(live&(x[...,-1]>0)).any(2)
    def prior(z):
        return (z.cumsum(1)-z)>0
    passed=prior((cross&(c==0)).any(2).astype(int))
    banned=prior(gate.astype(int))
    pg=~passed&banned.any(2)
    py=prior(reached.any(2).astype(int))
    sel=(pg|py)&~prior(success.astype(int))
    i,t=np.nonzero(sel)
    seen=np.arange(20)<t[:,None]
    info=seen&(gate.any(2)|reached.any(2))[i]
    other=seen&~info
    need=info.sum(1)
    ok=need<=other.sum(1)
    rank=np.where(other,np.random.default_rng(s).random(other.shape),2.).argsort(1).argsort(1)
    masks=np.stack((seen,seen&False,seen&~info,seen&(rank>=need[:,None])),1)
    assert np.all(masks[ok,2].sum(1)==masks[ok,3].sum(1)) and (need>0).all()
    return i,t,pg[i,t],py[i,t],ok,banned[i,t],masks


def probe(head):
    est=Partial(head,4,False)
    count=1 if head=='Point' else 256
    @jax.jit
    def batch(weights,x,l,masks,banned,key):
        live=(j.arange(75)<l[...,None])[:,None]&masks[...,None]
        v=live.reshape(len(x),4,-1)
        past=x.reshape(len(x),-1,14)
        blank=j.zeros((len(x),4))
        keys=jax.random.split(key,count)
        def arm(valid):
            def sample(k):
                return est.apply(weights,(past,valid,blank,blank.astype(bool)),0,k)
            z=jax.vmap(sample)(keys).swapaxes(0,1)
            g=j.take_along_axis(banned,z[:,:,:3].argmax(-1),1)
            y=z[:,:,3]
            dx=(past[:,None,:,-5]-1.)**2
            near=dx+(past[:,None,:,-4]-y[:,:,None])**2<.115**2
            neg=(near&v[:,0,None,:]).any(-1)
            outside=j.abs(y)>.75
            return j.stack([g,neg|outside,outside,j.isfinite(z).all(2)],2).sum(1)
        return jax.lax.map(arm,v.swapaxes(0,1))
    return batch


def run(s):
    guard(145)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    banks={}
    for sp in ('Train',*SPLITS):
        x,l,sha=bank(s,sp)
        banks[sp]=(x,l,sha,prefixes(x,l,s))
    for head in HEADS:
        model=modeldir(137,s)/('Fit'+head+'.msgpack')
        params=load_model(model,LEARN)
        estimate=probe(head)
        for sid,(sp,(x,l,sha,pref)) in enumerate(banks.items()):
            guard(145)
            i,t,g,y,ok,banned,masks=pref
            parts=[]
            for start in range(0,len(i),64):
                ix=np.minimum(np.arange(start,start+64),len(i)-1)
                key=jax.random.fold_in(jax.random.PRNGKey(ES+s+sid*100),start)
                block=estimate(params,x[i[ix]],l[i[ix]],masks[ix],banned[ix],key)
                parts.append(np.asarray(block)[:,:len(i)-start])
            hits=np.concatenate(parts,1)
            n=1 if head=='Point' else 256
            assert (hits[:,:,-1]==n).all()
            for mask,values in zip(MASKS,hits):
                m=mask+head
                write(file(145,s,m,sp),method=m,seed=s,split=sp,eval_seed=ES,protocol=digest(PLAN),
                      source_sha=sha,est_sha=digest(model),lane=i,episode=t+1,gate=g,y=y,matched=ok,
                      count=n,invalid=values[:,:3])
            note(145,s,head,sp,len(i),'verified')


if __name__=='__main__':
    run(int(sys.argv[1]))
