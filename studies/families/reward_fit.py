"""E123. Identical public prefixes, encoder, attention and update schedule."""
import optax
import hashlib,sys,json
from reward_transfer import *
import jax
import jax.numpy as j
from flax import linen as nn
from prefix_model import Read,Estimator,Memory,encode,Agent
from prefix_world import Game,key
from prefix_run import save_model,archive,load_model,sample

class Density(nn.Module):
    d:int
    components:int

    @nn.compact
    def __call__(self,mem,mask,key,count=1,target=None,noise=None,x=None):
        n=len(mem)
        slots=self.param('query',nn.initializers.normal(.1),(1,4,32))
        h=Read(name='read')(j.broadcast_to(slots,(n,4,32)),mem,mask)
        # Same shape as the time/noise query, independent of target and history.
        q=nn.Dense(32,name='inp')(j.ones((n,1,self.d+1)))
        u=Read(name='velocity')(q,h,j.ones(h.shape[:2],bool))
        pred=nn.Dense(self.components*(2*self.d+1),name='out')(u[:,0])
        pars=pred.reshape(n,self.components,-1)
        logits=pars[:,:,0]
        mu,logsd=j.split(pars[:,:,1:],2,axis=-1)
        logsd=j.clip(logsd,-4.,1.)
        if target is not None:
            logp=-(logsd+.5*((target[:,None]-mu)*j.exp(-logsd))**2).sum(-1)
            return -jax.scipy.special.logsumexp(jax.nn.log_softmax(logits)+logp,axis=-1).mean()/self.d
        comp=jax.random.categorical(jax.random.fold_in(key,11),logits,shape=(count,n)).T
        ix=j.arange(n)[:,None],comp
        return mu[ix]+j.exp(logsd[ix])*noise

def net(e,m):
    d={81:4,80:18,84:2,90:9}[e]
    if m in ('FM','OldGaussian'):return Estimator(m.removeprefix('Old'),d)
    return Density(d,1 if m=='Gaussian' else 4)

def model(e,s,m):
    if m=='OldGaussian':return load_model(modeldir(e,s)/'FitGaussianFull.msgpack')
    return load_model(modeldir(123,s)/(TASK[e]+m+'.msgpack'),PLAN)

def optimize(e,s,m,est,init,w,data,L):
    file=modeldir(123,s)/(TASK[e]+m+'.msgpack')
    if file.with_suffix('.json').exists():
        return load_model(file,PLAN)
    p=dict(estmem=w,est={'params':init})
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
    state=opt.init(p)
    def loss(p,b,rng):
        x,mask,_,target,_=b
        return est.apply(p['est'],encode(p['estmem'],x),mask,rng,target=target,x=x)
    @jax.jit
    def block(p,state,data,indices):
        def step(carry,i):
            p,state=carry
            b=sample(data,key(s,i+300),min(L,data[0].shape[1]),j.int32(len(data[0])))
            val,grad=jax.value_and_grad(loss)(p,b,key(s,i+7000))
            updates,state=opt.update(grad,state,p)
            return (optax.apply_updates(p,updates),state),val
        return jax.lax.scan(step,(p,state),indices)
    start=time.monotonic()
    rows=[]
    for i in range(100,2001,100):
        guard(123)
        (p,state),vals=block(p,state,data,j.arange(i-100,i))
        value=float(vals.mean())
        assert np.isfinite(value)
        rows.append({'train/updates':i,'train/loss':value,'train/seconds':time.monotonic()-start})
        write(file.with_suffix('.progress'),rows=rows)
        if i%500==0:
            save_model(file if i==2000 else file.with_name(file.stem+str(i)+'.msgpack'),p,rows,PLAN)
            note(e,s,m,rows[-1])
    return p

def fit(e,s):
    guard(123)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    game=Game(e,s)
    data=archive(game)
    # Last reward channel stays separate from other transition fields.
    x=data[0]
    assert np.isfinite(x).all() and x.shape[0]==len(data[3]) and data[3].shape[1]==game.d
    pr=hashlib.sha256()
    for a in data: pr.update(np.ascontiguousarray(a))
    sha=pr.hexdigest()
    note('archive',e,s,x.shape,sha)
    data=jax.device_put(data)
    dest=modeldir(123,s)
    dest.mkdir(parents=True,exist_ok=True)
    L=game.k*game.h
    x0,mask,_,target,_=sample(data,key(s,500),8)
    w=Memory().init(key(s,51),x0)
    v=encode(w,x0)
    prev=None
    for m in HEADS[:-1]:
        guard(123)
        est=net(e,m)
        init=est.init(key(s,52),v,mask,key(s,500),target=target,x=x0)['params']
        common={k:z for k,z in init.items() if k!='out'}
        if prev is not None:
            jax.tree.map(np.testing.assert_equal, jax.device_get(prev),jax.device_get(common))
        prev=common
        trained=optimize(e,s,m,est,init,w,data,L)
        assert all(np.isfinite(np.asarray(u)).all() for u in jax.tree.leaves(trained))
        n=sum(u.size for u in jax.tree.leaves(trained))
        write(dest/(TASK[e]+m+'.input.json'),sha256=sha,shared_init=hashlib.sha256(b"".join(np.asarray(a).tobytes() for a in jax.tree.leaves((w,common)))).hexdigest(),n_params=n,targets=game.d,
              archive_n=len(data[0]),length=L,n_steps=int(data[-1].sum()),seed=s,kind=m,
              protocol=digest(PLAN),source=digest(REPO/'studies/families/reward_fit.py'))
        note('trained',e,s,m,n)
if __name__=='__main__':fit(int(sys.argv[2]),int(sys.argv[1])%100)
