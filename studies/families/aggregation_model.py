"""Predict compatibility from observed events. No world parameters in scoring."""
from aggregation_spec import *
from learned_evidence import Events,inputs
from prefix_run import load_model,save_model
from flax import linen as nn
import jax
import jax.numpy as j
import optax

class Pool(nn.Module):
    @nn.compact
    def __call__(self,feat,mask):
        # feat: [map, candidate, episode, feature]
        m=mask[:,None,:,None]
        hidden=nn.relu(nn.Dense(16)(feat))
        n=m.sum(2)
        avg=(m*hidden).sum(2)/j.maximum(n,1)
        peak=j.where(m,hidden,0.).max(2)
        length=j.broadcast_to(j.log1p(n),(*avg.shape[:-1],1))
        pooled=j.concatenate([avg,peak,length],-1)
        return nn.Dense(1)(nn.relu(nn.Dense(32)(pooled)))[...,0]

def summaries(p,x,l,codes):
    # Return [B,M,axis,K,features] per candidate for all past episodes.
    xy,y=inputs(x)
    valid=j.arange(75)<l[...,None]
    def axis(i,values):
        event=y[...,i]
        def one(value):
            z=j.broadcast_to(value[:,None,None,:],(*xy.shape[:3],value.shape[-1]))
            logits=Events().apply(p[str(i)],xy,z)[...,i]
            prob=jax.nn.sigmoid(logits)
            err=j.where(valid,j.abs(event-prob),0.)
            nll=-j.log(j.clip(1.-err,1e-6,1.))
            return j.stack([err.max(2),nll.sum(2),err.sum(2), (event*valid).sum(2),
                            (err*event).max(2), (err*(1.-event)).max(2),l],-1)
        return jax.lax.map(one,values.swapaxes(0,1)).swapaxes(0,1)
    gate=axis(0,j.broadcast_to(j.eye(3),(len(l),3,3)))
    g=gate[j.arange(len(l))[:,None],codes[...,0].astype(int)]
    return j.stack([g,axis(1,codes[...,1:])],2)

def transform(feat):
    return j.log1p(feat)

def apply(pool,feat,mask):
    return j.stack([Pool().apply(pool[str(i)],transform(feat[:,:,i]),mask) for i in (0,1)],-1)

@jax.jit
def score(net,pool,x,l,codes):
    feats=summaries(net,x,l,codes)
    mx=feats[...,0].max(-1)-.5
    nll=feats[...,1].sum(-1)
    # subtract minimum before logsumexp, held fixed for all candidates
    best=nll[:,:32].min(1,keepdims=True)
    gap=nll-best
    ll=gap+j.log(j.exp(-gap[:,:32]).mean(1,keepdims=True))
    learned=apply(pool,feats,l>0)
    risk=j.stack([mx,ll,learned],-1)
    return j.where(l.sum(1)[:,None,None,None]>0,risk,-.5)

def get_data(s):
    file=modeldir(130,s)/'attempts.npz'
    f=read(file)
    assert f['protocol']==digest(out(130)/'registered.md') and len(set(f['index']))==384
    model=load_model(modeldir(153,s)/'FitEvidence.msgpack',out(153)/'registered.md')
    assert np.array_equal(model['order'],[0,1])
    t=f['target']
    assert t.shape==(384,4) and f['x'].shape==(384,20,75,14)
    codes=np.stack([t[:,:3].argmax(1),t[:,3]],1).astype('f')
    return model['model'],codes,f['x'],f['length'].astype('i')

def train(s,net,codes,x,l):
    guard(154)
    d=modeldir(154,s)
    d.mkdir(exist_ok=True,parents=True)
    path=d/'FitPool.msgpack'
    if path.with_suffix('.json').exists():return load_model(path,PLAN)
    rng=np.random.default_rng([154,s])
    summarize=jax.jit(summaries)
    def examples(ix):
        # Match (history, true axis) to independently drawn training axes.
        batch=np.stack([codes[ix],*(codes[rng.choice(ix,len(ix))] for _ in range(16))],1)
        return summarize(net,x[ix],l[ix],batch),j.asarray(l[ix])
    idx=np.arange(384)
    data=examples(idx[idx%128<112])
    valid=examples(idx[idx%128>=112])
    key=jax.random.PRNGKey(154000+s)
    p={str(i):Pool().init(jax.random.fold_in(key,i),j.zeros((1,1,20,7)),j.ones((1,20),bool)) for i in range(2)}
    opt=optax.adam(.001)
    @jax.jit
    def block(state,data,start):
        feat,length=data
        def step(c,it):
            p,st=c
            a,b,d=jax.random.split(jax.random.fold_in(key,it+100),3)
            idx=jax.random.randint(a,(128,),0,len(feat))
            pair=j.stack([j.zeros(128,'i'),jax.random.randint(b,(128,),1,17)],1)
            mask=j.arange(20)<jax.random.randint(d,(128,1),1,20)
            sample=feat[idx[:,None],pair]
            def objective(w):
                out=apply(w,sample,mask)
                return optax.sigmoid_binary_cross_entropy(out,j.array([0.,1.])[None,:,None]).mean()
            loss,grad=jax.value_and_grad(objective)(p)
            delta,st=opt.update(grad,st,p)
            return (optax.apply_updates(p,delta),st),loss
        return jax.lax.scan(step,state,start+j.arange(100))
    state=(p,opt.init(p))
    rows=[]
    for it in range(0,2000,100):
        guard(154)
        state,val=block(state,data,j.int32(it))
        assert np.isfinite(val).all()
        rows.append({'train/updates':it+100,'train/bce':float(val.mean())})
        if it==900:save_model(d/'FitPool1000.msgpack',state[0],rows,PLAN)
    p=state[0]
    @jax.jit
    def validate(p,feat):
        def one(k):
            z=apply(p,feat,j.broadcast_to(j.arange(20)<k,(len(feat),20)))
            return j.stack([(z[:,0]>0).mean(0),(z[:,1:]>0).mean((0,1))])
        return jax.lax.map(one,j.arange(1,20))
    perf=np.array(validate(p,valid[0]))
    for i,a in enumerate(['gate','goal']):
        for c,b in enumerate(['true','random']):rows[-1][f'validation/{a}_{b}_reject']=float(perf[:,c,i].mean())
    save_model(path,p,rows,PLAN)
    note('pool',s,rows[-1])
    return p
