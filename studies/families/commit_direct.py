"""Public-history Transformer. DPT offline labels and ASTEROID rolling curriculum."""
import sys
import jax
import jax.numpy as j
import optax
from flax import serialization
from commit_specs import *
from belief_net import Student,policy_loss
from belief_transfer import empty,read,add

def policy(e):
    return Student(2,True) if e==76 else Student(6,False)
def apply(e,w,x,mask,q):
    return policy(e).apply(w,x,mask,q,j.zeros((len(x),0,32 if e==76 else 64)))
def dark_teacher(s):
    from commit_dark import teacher,T,restored,Protocol
    ck=teacher(s)/'policy.msgpack'
    meta=json.loads((ck.parent/'fit.json').read_text())
    assert digest(ck)==meta['sha256']
    return Protocol('darkpoint',20,75),restored(ck),T.TaskSettings(**meta['settings'])
def offline(s):
    from e30_train import dataset,T
    data,split,_=dataset()
    p,ctrl,cfg=dark_teacher(s)
    ids=split['train']
    frames=data['frames'][ids]
    q=frames[:,:,:27]
    feed=np.roll(frames[:,:,27:],-1,axis=1)
    x=np.concatenate((q,feed[:,:,1:],feed[:,:,:1]),-1)
    valid=data['valid'][ids].astype(bool)
    ep=np.rint(q[:,:,26]*20).astype(int)
    z=T.encode_context(ctrl,j.asarray(data['z'][ids]),cfg)
    @jax.jit
    def expert(obs,code):
        return j.tanh(T.action_from_code(ctrl,obs,j.broadcast_to(code[:,None],(*obs.shape[:2],32)),cfg)[0])
    y=np.concatenate([np.asarray(expert(q[i:i+24,:,:26],z[i:i+24])) for i in range(0,len(q),24)])
    return x,q,y,valid,ep

def dark_sampler(s,train):
    from commit_dark import T,ARCHIVE,worlds,resets,aggregate
    from e30_train import INPUT
    p,ctrl,cfg=dark_teacher(s)
    if train:
        ids=np.asarray(json.loads((INPUT/'split.json').read_text())['train'])
        with np.load(ARCHIVE) as f:
            pool=[f[a][ids] for a in ('layout','budget','seeds')]
    @jax.jit
    def run(w,layout,budget,keys,offsets,gains,k):
        n=len(layout)
        home,state=p.start(layout,budget,keys)
        if not train:homes=resets(p,layout,home,offsets)
        if train:z=T.encode_context(ctrl,p.context(layout),cfg)
        def step(carry,t):
            state,mem=carry
            ep=state.episode
            q=j.concatenate([p.public(state,budget),(ep/20)[:,None]],-1)
            if train:
                label=j.tanh(T.action_from_code(ctrl,q[:,:26],z,cfg)[0])
            a=apply(76,w,*read(mem),q)
            if train:
                a=j.where(k==1,label,a)
                reset,command=home,a
            else:
                reset=jax.tree.map(lambda x:x[j.minimum(ep+1,19),j.arange(n)],homes)
                command=j.clip(a*gains[j.arange(n),j.minimum(ep,19)],-1.,1.)
            nxt,ev=p.step(state,reset,layout,budget,command)
            feed=p.feedback(ev._replace(action=a))
            tok=j.concatenate([q,feed[:,1:],feed[:,:1]],-1)
            active=ev.valid&(ep<k)
            mem=add(mem,tok,ev.ended,active)
            trace=(tok,q,label,active,ep) if train else (ep,active,ev.reward,ev.cost,ev.ended,a)
            return (nxt,mem),trace
        init=state,empty(n,128,20,34)
        if train:
            shape=jax.eval_shape(step,init,j.int32(0))[1]
            blank=jax.tree.map(lambda x:j.zeros(x.shape,x.dtype),shape)
            def masked(c,t):
                return jax.lax.cond((c[0].episode<k).any(),lambda:step(c,t),lambda:(c,blank))
        else:masked=step
        return jax.lax.scan(masked,init,j.arange(1500))[1]
    def collect(w,ids,k):
        seq=run(w,*(j.asarray(x[ids]) for x in pool),None,None,j.int32(k))
        return [np.swapaxes(np.asarray(x),0,1) for x in seq]
    def evaluate(w,sp):
        scene=worlds(p,sp)
        ep,v,r,c,done,a=map(np.asarray,run(w,*scene,j.int32(20)))
        assert (done.sum(0)==20).all() and np.isfinite(a).all()
        return dict(world=scene[0],budget=scene[1],keys=scene[2],offsets=scene[3],gains=scene[4],
                    reward=aggregate(ep,v,r),cost=aggregate(ep,v,c),length=aggregate(ep,v,v))
    return collect if train else evaluate

def pack(seq,last):
    x,q,y,v,ep=seq
    n,t=v.shape
    rows=np.arange(n)[:,None]
    ix=np.argsort(~v,axis=1,kind='stable')
    x,q,y,ep=(a[rows,ix] for a in (x,q,y,ep))
    lengths=v.sum(1)
    peaks=np.zeros((n,20),int)
    start=np.zeros(n,int)
    for i,l in enumerate(lengths):
        assert l>0 and np.isfinite(x[i,:l]).all()
        if last:start[i]=np.flatnonzero(ep[i,:l]==last-1)[0]
        for k in np.unique(ep[i,:l]):
            times=np.flatnonzero(ep[i,:l]==k)
            peaks[i,k]=times[x[i,times,-1].argmax()]
    return x,q,y,ep,peaks,start,lengths

def minibatches(data,rng,size,window):
    x,q,y,ep,peaks,start,lengths=data
    i=rng.integers(len(x),size=(size,64))
    t=rng.integers(start[i],lengths[i])
    prev=ep[i,t][...,None]+np.arange(-20,0)
    recent=t[...,None]+np.arange(-window,0)
    mask=np.concatenate((prev>=0,recent>=0),-1)
    pos=np.concatenate((peaks[i[...,None],prev.clip(min=0)],recent.clip(min=0)),-1)
    assert np.all((pos<t[...,None])|~mask)
    return x[i[...,None],pos]*mask[...,None],mask,q[i,t],y[i,t]

def fit(e,s,m):
    root=folder(e,s)
    root.mkdir(exist_ok=True,parents=True)
    target=root/(m+'.msgpack')
    meta=target.with_suffix('.json')
    if meta.exists():
        assert digest(target)==json.loads(meta.read_text())['sha']
        return serialization.msgpack_restore(target.read_bytes())
    start=time.monotonic()
    L,d,f,q=(128,32,34,27) if e==76 else (81,64,64,56)
    w=policy(e).init(jax.random.PRNGKey(s),j.zeros((1,L+20,f)),j.ones((1,L+20),bool),j.zeros((1,q)),j.zeros((1,0,d)))
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adam(.0003))
    def loss(params,b):
        x,mask,query,y=b
        return policy_loss(apply(e,params,x,mask,query),y,e==76)
    @jax.jit
    def update(w,state,batches):
        def step(c,b):
            w,state=c
            value,g=jax.value_and_grad(loss)(w,b)
            u,state=opt.update(g,state,w)
            return (optax.apply_updates(w,u),state),value
        return jax.lax.scan(step,(w,state),batches)
    rng=np.random.default_rng(s)
    online=m=='ASTEROID'
    if online:
        if e==76:collect=dark_sampler(s,True)
        else:
            from commit_xland import sampler
            collect=sampler(s)
        ids=rng.permutation(648 if e==76 else 448)
    data=None
    logs=[]
    fresh=labels=0
    for k in range(1,21):
        check(e)
        if online:
            ix=ids[np.arange((k-1)*32,k*32)%len(ids)]
            part=pack(collect(w,ix,k),k)
            fresh+=int(part[-1].sum())
            labels+=int((part[-1]-part[-2]).sum())
            data=part if data is None else tuple(np.concatenate(pair) for pair in zip(data,part))
        elif data is None:
            data=pack(offline(s),0)
            labels=int(data[-1].sum())
        if online or k==1:state=opt.init(w)
        errors=[]
        for _ in range(10):
            (w,state),v=update(w,state,minibatches(data,rng,20,L))
            errors.append(np.asarray(v))
        assert np.isfinite(errors).all()
        logs.append({'train/updates':200*k,'train/loss':float(np.mean(errors)),'train/fresh_steps':fresh,
                     'train/labels':labels,'train/seconds':time.monotonic()-start})
        note(m,s,k,logs[-1])
    target.write_bytes(serialization.to_bytes(w))
    write(meta,sha=digest(target),source=digest(REPO/'studies/families/commit_direct.py'),rows=logs,
          expert_queries=fresh if online else labels,training_labels=labels,protocol=digest(SPEC))
    return w

def main(s,m):
    check(76)
    assert s in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    w=fit(76,s,m)
    actor=digest(folder(76,s)/(m+'.msgpack'))
    evaluate=dark_sampler(s,False)
    for sp in SPLITS:
        if raw(76,s,m,sp).exists():continue
        tick=time.monotonic()
        save(76,s,m,sp,'commit_direct.py',**evaluate(w,sp),actor=actor,seconds=time.monotonic()-tick)
if __name__=='__main__':main(int(sys.argv[1])%100,sys.argv[2])
