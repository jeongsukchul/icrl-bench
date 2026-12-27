"""Learn compatibility solely from observed transitions in the offline training split."""
import jax
import jax.numpy as j
from flax import linen as nn
import optax
import numpy as np
from matched_spec import E, PLAN, modeldir, digest, write, guard, out, note
from prefix_run import save_model, load_model

class Events(nn.Module):
    @nn.compact
    def __call__(self, x, z):
        h=j.concatenate((x,z),axis=-1)
        for _ in range(2):
            h=nn.relu(nn.Dense(64)(h))
        return nn.Dense(2)(h)

def inputs(x):
    return x[...,[0,1,-5,-4]],x[...,[ -3,-1]]

def predict(p,xy,z):
    return j.stack([Events().apply(a,xy,b) for a,b in zip(p,(z[...,:3],z[...,3:]))],-2)

def loss(p,xy,z,y):
    return optax.sigmoid_binary_cross_entropy(predict(p,xy,z),y[:,None,:]).mean(0)

def fit(s):
    guard()
    assert E==153
    directory=modeldir(E,s)
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'FitEvidence.msgpack'
    source=modeldir(130,s)/'attempts.npz'
    assert digest(source)==source.with_suffix('.sha').read_text()
    with np.load(source) as data:
        assert data['protocol']==digest(out(130)/'registered.md')
        assert len(set(data['index']))==384
        valid=np.arange(75)<data['length'][...,None]
        codes=data['target'].astype('f')
        held=np.arange(len(codes))%128>=112
        owners=np.nonzero(valid)[0]
        xy,events=inputs(data['x'][valid])
    bank=np.stack((codes[~held,:3].argmax(1),codes[~held,3]),1).astype('f')
    if path.with_suffix('.json').exists():
        p=load_model(path,PLAN)
        return p['model'],p['order'],bank
    tr=~held[owners]
    x,z,y=map(j.asarray,(xy[tr],codes[owners[tr]],events[tr]))
    key=jax.random.PRNGKey(153000+s)
    init=tuple(Events().init(jax.random.fold_in(key,-i+2),x[:1],z[:1,:d]) for i,d in enumerate((3,1)))
    optimizer=optax.adam(.002)
    @jax.jit
    def block(state,x,z,y,start):
        def step(c,i):
            p,st=c
            idx=jax.random.randint(jax.random.fold_in(key,i+100),(1024,),0,len(x))
            v,gr=jax.value_and_grad(lambda a:loss(a,x[idx],z[idx],y[idx]).mean())(p)
            delta,st=optimizer.update(gr,st,p)
            return (optax.apply_updates(p,delta),st),v
        return jax.lax.scan(step,state,start+j.arange(100))
    state=init,optimizer.init(init)
    log=[]
    for start in range(0,4000,100):
        guard()
        state,ls=block(state,x,z,y,j.int32(start))
        assert np.isfinite(ls).all()
        log.append({'train/updates':start+100,'train/loss':float(ls.mean())})
        if (start+100)%1000==0 and start+100<4000:
            save_model(path.with_stem(f'FitEvidence{start+100}'),state[0],log,PLAN)
    p=state[0]
    v=owners[~tr]
    alt=np.arange(384)
    alt[held]=np.roll(alt[held],1)
    val,shuffled=[np.array(loss(p,*map(j.asarray,(xy[~tr],codes[ids],events[~tr])))) for ids in (v,alt[v])]
    order=np.array([0,1] if val.trace()<=val[:,::-1].trace() else [1,0])
    assert np.isfinite(val).all() and np.isfinite(shuffled).all()
    write(directory/'validation.json',validation=val.tolist(),shuffled=shuffled.tolist(),
          train_rate=events[tr].mean(0).tolist(),transitions=int(tr.sum()),order=order.tolist(),source=digest(source))
    log[-1].update({'validation/bce':float(val[np.arange(2),order].mean()),
                    'validation/shuffled':float(shuffled[np.arange(2),order].mean())})
    note('train',s,log[-1],order)
    save_model(path,dict(model=p,order=order),log,PLAN)
    return p,order,bank

@jax.jit
def scores(p,order,x,l,candidates):
    """No map, event simulator or hand-labelled contradictions are inputs."""
    valid=(j.arange(x.shape[2])<l[...,None]).reshape(len(l),-1)
    xy,ev=inputs(x.reshape(len(l),-1,x.shape[-1]))
    def axis(i,values):
        def one(value):
            z=j.broadcast_to(value[:,None,:],(*xy.shape[:2],value.shape[-1]))
            logits=Events().apply(p[str(i)] if isinstance(p,dict) else p[i],xy,z)[...,order[i]]
            diff=j.abs(jax.nn.sigmoid(logits)-ev[...,order[i]])
            return j.where(valid,diff,0.).max(1)
        return jax.lax.map(one,values.swapaxes(0,1)).T
    gate=axis(0,j.broadcast_to(j.eye(3),(len(x),3,3)))
    y=axis(1,candidates[...,1:])
    return j.stack((j.take_along_axis(gate,candidates[...,0].astype(int),axis=1),y),-1)

def choose(model,x,l,proposals,s,sid,block):
    p,order,bank=model
    rng=np.random.default_rng([2026124153,s,sid,block])
    draws=bank[rng.integers(len(bank),size=(len(x),32))]
    z=np.concatenate([draws,*proposals.values()],axis=1)
    u=np.asarray(scores(p,order,x,l,z))
    assert np.isfinite(u).all()
    prior=u[:,:32]
    ok=prior<=.5
    idx=np.where(ok.any(1),ok.argmax(1),prior.argmin(1))
    repl=np.take_along_axis(draws,idx[:,None,:],axis=1)[:,0]
    risks=dict(zip(proposals,np.split(u[:,32:],len(proposals),axis=1)))
    return repl,risks,~ok.any(1)
