"""Per-transition proper log scores. Neither padding nor a subsequent reset is evidence."""
import jax
import jax.numpy as j
import numpy as np
import optax
from flax import linen as nn
from event_spec import modeldir, PLAN, note, guard
from prefix_run import load_model,save_model
from prefix_world import key

def events(e,x,l):
    # [world, episode, step, feature]
    t=j.arange(x.shape[2])
    live=t<l[...,None]
    if e==90:
        u=j.concatenate((x[...,:3],x[...,5:11]),-1)
        y=(x[...,11:19].argmax(-1)-1)[...,None]
    else:
        # 50 image coordinates, public goal (5), step, episode, action (6).
        assert x.shape[-1]==65
        u=j.concatenate((x[...,:55],x[...,57:63]),-1)
        change=(x[...,:50]!=j.roll(x[...,:50],-1,axis=2)).any(-1)
        hit=x[...,-1]>0
        avail=(t+1<l[...,None])&(x[...,57:63].argmax(-1)>=3)&~hit
        y=j.stack((hit,change,avail),-1).astype(j.int32)
    return u,y,live

class Event(nn.Module):
    e:int
    @nn.compact
    def __call__(self,u,z):
        # Dot product for every history-candidate pair without repeating the history encoder.
        channels=7 if self.e==90 else 2
        a=nn.silu(nn.Dense(96)(u))
        a=nn.Dense(32*channels)(a).reshape(*u.shape[:2],channels,32)
        b=nn.silu(nn.Dense(96)(z))
        b=nn.Dense(32)(b)
        return j.einsum('btcd,bnd->bntc',a,b)/j.sqrt(32.)
def loss_per(e,logits,y):
    if e==90:
        return -j.take_along_axis(jax.nn.log_softmax(logits),y[:,None],axis=-1)[...,0]
    losses=jax.nn.softplus(logits*(1-2*y[:,None,:,:2]))
    return losses[...,0]+losses[...,1]*y[:,None,:,2]
def scores(nll,live):
    a=j.where(live[:,None],nll,0.)
    peak=a.max(-1)
    prob=1.-j.exp(-peak)
    return j.stack((j.maximum(.5,prob),prob,peak,a.sum(-1)),axis=1)

def fit(i,g,bank):
    path=modeldir(i,g.s)/'EventFit.msgpack'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.with_suffix('.json').exists():return load_model(path,PLAN)
    x,l,t,w=bank
    z=j.tanh(t) if g.e==82 else t
    u,y,live=events(g.e,x,l)
    net=Event(g.e)
    opt=optax.adam(.002)
    valid=np.argwhere(np.asarray(live))
    train=j.asarray(valid[valid[:,0]<336],dtype=j.int32)
    val=j.asarray(valid[valid[:,0]>=336],dtype=j.int32)
    def batch(ix):
        a,b,c=ix.T
        return u[a,b,c,None,:],y[a,b,c,None,:],z[a,None,:]
    a,b,c=batch(train[:4])
    init=net.init(key(g.s,8100),a,c)
    def loss(p,idx):
        a,b,c=batch(idx)
        return loss_per(g.e,net.apply(p,a,c),b).mean()
    @jax.jit
    def block(state,offset):
        def step(st,t):
            p,os=st
            idx=train[jax.random.randint(key(g.s,8200+t),(512,),0,len(train))]
            v,grad=jax.value_and_grad(loss)(p,idx)
            upd,os=opt.update(grad,os,p)
            return (optax.apply_updates(p,upd),os),v
        return jax.lax.scan(step,state,j.arange(100)+offset)
    st=init,opt.init(init)
    rows=[]
    for k in range(0,3000,100):
        guard(i)
        st,v=block(st,j.int32(k))
        f=float(v.mean())
        assert np.isfinite(f)
        rows.append({'train/updates':k+100,'train/nll':f})
    # Whole histories are held out and their codes cyclically swapped.
    @jax.jit
    def verify(ix):
        a,b,c=batch(ix)
        wrong=z[336+(ix[:,0]-336+1)%48,None,:]
        def val_loss(code):return loss_per(g.e,net.apply(st[0],a,code),b).mean()
        return val_loss(c),val_loss(wrong),(b[...,0]==(6 if g.e==90 else 1)).mean()
    vals=np.array(verify(val))
    assert np.isfinite(vals).all()
    rows[-1].update(dict(zip(('valid/nll','valid/shuffled_nll','valid/hit_rate'),map(float,vals))))
    note(i,g.s,'event',len(train),len(val),rows[-1])
    save_model(path,st[0],rows,PLAN)
    return st[0]
