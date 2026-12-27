"""Frozen mean codes and paired full-history fits. One device per task and seed."""
import sys,json,hashlib,time
import numpy as np
import jax
import jax.numpy as j
import optax
from flax import linen as nn
from vae_spec import *
from prefix_model import Memory,Estimator,encode
from prefix_world import Game,key
from prefix_run import archive,load_model,save_model,sample
from reward_fit import Density,PLAN as OLD

class Codec(nn.Module):
    d:int
    z:int
    def setup(self):
        self.enc=nn.Sequential([nn.Dense(128),nn.silu,nn.Dense(128),nn.silu,nn.Dense(2*self.z)])
        self.dec=nn.Sequential([nn.Dense(128),nn.silu,nn.Dense(128),nn.silu,nn.Dense(self.d)])
    def posterior(self,x):
        mu,lv=j.split(self.enc(x),2,-1)
        return mu,lv.clip(-12,4)
    def decode(self,z):return self.dec(z)
    def __call__(self,x,r,variational):
        mu,lv=self.posterior(x)
        z=mu+variational*j.exp(.5*lv)*jax.random.normal(r,mu.shape)
        rec=j.square(self.dec(z)-x).mean()
        kl=.5*(j.exp(lv)+mu**2-1-lv).mean()*variational
        return rec+.01*kl,(rec,kl)

def optimizer():return optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
def normalize(y):
    center=y.mean(0)
    scale=j.maximum(y.std(0),1e-4)
    return (y-center)/scale,dict(center=np.asarray(center),scale=np.asarray(scale))

def representation(e,s,v,c):
    if v=='Std':return normalize(c)
    if v=='PCA':
        a=np.asarray(c,dtype='d')
        center=a.mean(0)
        axes=np.linalg.svd(a-center,full_matrices=False)[2][:width(e,v)].astype('f')
        y,meta=normalize(j.asarray((a-center)@axes.T,j.float32))
        return y,dict(meta,origin=center.astype('f'),axes=axes)
    path=file(e,s,v,'Codec')
    model=Codec(c.shape[1],width(e,v))
    var=float(v!='AE')
    cs=s+1000
    if not path.exists() or not path.with_suffix('.json').exists():
        opt=optimizer()
        p=model.init(key(cs,12),c[:1],key(cs,13),var)
        @jax.jit
        def block(state,steps):
            def step(state,i):
                params,st=state
                ix=jax.random.randint(key(cs,i+50),(64,),0,len(c))
                (loss,(rec,kl)),grad=jax.value_and_grad(model.apply,has_aux=True)(params,c[ix],key(cs,i+5000),var)
                upd,st=opt.update(grad,st,params)
                return (optax.apply_updates(params,upd),st),j.stack([loss,rec,kl])
            return jax.lax.scan(step,state,steps)
        rows=[]; state=(p,opt.init(p)); t=time.monotonic()
        for i in range(100,4001,100):
            guard()
            state,vals=block(state,j.arange(i-100,i))
            loss,rec,kl=np.asarray(vals.mean(0))
            assert np.isfinite([loss,rec,kl]).all()
            rows.append({'train/updates':i,'train/loss':float(loss),'train/reconstruction':float(rec),
                         'train/kl':float(kl),'train/seconds':time.monotonic()-t})
        save_model(path,state[0],rows,PLAN)
        note('codec',path.name,rows[-1])
    p=load_model(path,PLAN)
    mu,lv=model.apply(p,c,method=model.posterior)
    y,meta=normalize(mu)
    return y,dict(meta,active=np.asarray(mu.std(0)>.1),kl=np.asarray(.5*(j.exp(lv)+mu**2-1-lv).mean(0)*var))

def estimator(d,h):return Estimator('FM',d) if h=='FM' else Density(d,1 if h=='Gaussian' else 4)
def fit_group(e,s,h,vs,data,targets,sha,*,file=file,width=width,guard=guard,plan=PLAN):
    if all(file(e,s,v,h).with_suffix('.json').exists() for v in vs):return
    d=width(e,vs[0])
    x,m,*_=sample(data,key(s,500),8)
    mem=Memory().init(key(s,51),x)
    est=estimator(d,h)
    params=est.init(key(s,52),encode(mem,x),m,key(s,500),target=j.zeros((len(x),d)),x=x)
    shared={k:a for k,a in params['params'].items() if k!='out'}
    init_hash=hashlib.sha256(b''.join(np.asarray(a).tobytes() for a in jax.tree.leaves((mem,shared)))).hexdigest()
    if d==data[3].shape[1]:
        base=json.loads(file(e,s,'Raw',h).with_suffix('.input.json').read_text())
        assert base['shared_init']==init_hash
    init=dict(estmem=mem,est=params)
    opt=optimizer()
    state=jax.tree.map(lambda a:j.stack([a]*len(vs)),(init,opt.init(init)))
    # Sample one common batch. The model axis has no shared parameters or gradient reduction.
    z=j.stack([targets[v] for v in vs],axis=1)
    train=(*data[:3],z,*data[4:])
    @jax.jit
    def block(state,train,steps):
        def step(state,i):
            x,mask,_,codes,_=sample(train,key(s,i+300),min(1500,train[0].shape[1]),j.int32(len(train[0])))
            def one(state,code):
                p,st=state
                def loss(p):
                    return est.apply(p['est'],encode(p['estmem'],x),mask,key(s,i+7000),target=code,x=x)
                val,grad=jax.value_and_grad(loss)(p)
                upd,st=opt.update(grad,st,p)
                return (optax.apply_updates(p,upd),st),j.stack([val,optax.global_norm(grad)])
            return jax.vmap(one)(state,codes.swapaxes(0,1))
        return jax.lax.scan(step,state,steps)
    logs=[[] for _ in vs]; start=time.monotonic()
    for i in range(100,2001,100):
        guard()
        state,stats=block(state,train,j.arange(i-100,i))
        values=np.asarray(stats)
        assert np.isfinite(values).all()
        for idx,v in enumerate(vs):
            path=file(e,s,v,h)
            logs[idx].append({'train/updates':i,'train/loss':float(values[:,idx,0].mean()),
                              'train/clip_fraction':float((values[:,idx,1]>1).mean()),'train/group_seconds':time.monotonic()-start})
            if i%500==0:
                dest=file(e,s,v,h,i)
                if not dest.with_suffix('.json').exists():
                    write(path.with_suffix('.input.json'),sha256=sha,shared_init=init_hash,targets=d,
                          protocol=digest(plan),method=name(e,v,h),seed=s)
                    save_model(dest,jax.tree.map(lambda a:a[idx],state[0]),logs[idx],plan)
        if i%500==0:note('update',h,vs,i,round(time.monotonic()-start,2))

def run(e,s):
    guard()
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    modeldir(E,s).mkdir(parents=True,exist_ok=True)
    g=Game(e,s)
    data=archive(g)
    sha=hashlib.sha256()
    for a in data:sha.update(np.ascontiguousarray(a))
    sha=sha.hexdigest()
    for h in HEADS:
        assert sha==json.loads(file(e,s,'Raw',h).with_suffix('.input.json').read_text())['sha256']
    note('archive',TASK[e],s,sha)
    data=jax.device_put(data)
    targets={}
    for v in CASES[1:]:
        y,meta=representation(e,s,v,data[3])
        assert np.isfinite(np.asarray(y)).all()
        targets[v]=y
        write(file(e,s,v,'Norm').with_suffix('.npz'),protocol=digest(PLAN),sha=sha,**meta)
    for vs in (CASES[1:4],CASES[4:]):
        for h in HEADS:fit_group(e,s,h,vs,data,targets,sha)
    note('fit complete',e,s)
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1])%100)
