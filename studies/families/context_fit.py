"""Fit E124 estimators on identical E123 batches, without updating rollout policies."""
import hashlib, json, sys,time
import jax
import jax.numpy as j
import numpy as np
from flax import linen as nn
import optax
from context_spec import *
from reward_fit import Density, PLAN as OLD
from prefix_model import Read,Estimator,Memory,encode
from prefix_world import Game,key
from prefix_run import save_model,archive,load_model,sample

class Alternative(nn.Module):
    d:int
    head:str
    @nn.compact
    def __call__(self,mem,mask,key,count=1,target=None,noise=None,x=None):
        n=len(mem)
        slots=self.param('query',nn.initializers.normal(.1),(1,4,32))
        h=Read(name='read')(j.broadcast_to(slots,(n,4,32)),mem,mask)
        q=nn.Dense(32,name='inp')(j.ones((n,1,self.d+1)))
        u=Read(name='velocity')(q,h,j.ones(h.shape[:2],bool))
        k=1 if self.d==4 else 2
        if self.head=='MSE':
            mu=nn.Dense(self.d,name='out')(u[:,0])
            if target is not None:return j.square(target-mu).mean()
            return j.broadcast_to(mu[:,None,:],(n,count,self.d))
        mixed=self.head=='Mixed'
        size=(2*k+(3 if k==1 else 256)) if mixed else 2*self.d+1
        pred=nn.Dense(size,name='out')(u[:,0])
        if mixed:
            mu,ls=j.split(pred[:,:2*k],2,-1)
            logits=pred[:,2*k:].reshape(n,-1,3 if k==1 else 16)
        else:mu,ls=j.split(pred[:,1:],2,-1)
        ls=ls.clip(-4,1)
        if target is not None:
            y=target if not mixed else (target[:,3:] if k==1 else target[:,:2])
            loss=ls+.5*j.square((y-mu)*j.exp(-ls))
            if mixed:
                labels=target[:,:3].argmax(-1,keepdims=True) if k==1 else j.floor((target[:,2:]+1)*8).clip(0,15).astype(j.int32)
                aux=optax.softmax_cross_entropy_with_integer_labels(logits,labels)
                return (loss.sum(-1)+aux.sum(-1)).mean()/self.d
            beta={'Beta05':.5,'Beta10':1.,'Beta00':0.}[self.head]
            return (loss*jax.lax.stop_gradient(j.exp(2*beta*ls))).mean()
        if not mixed:return mu[:,None]+j.exp(ls[:,None])*noise
        y=mu[:,None]+j.exp(ls[:,None])*(noise[:,:,3:] if k==1 else noise[:,:,:2])
        if k==1:
            gate=j.broadcast_to(jax.nn.one_hot(logits[:,0].argmax(1),3)[:,None,:],(n,count,3))
            return j.concatenate([gate,y],2)
        hazard=(logits.argmax(-1)+.5)/8-1
        return j.concatenate([y,j.broadcast_to(hazard[:,None],(n,count,16))],2)

def net(e,v,h):
    d=DIMS[e][v]
    if h=='FM':return Estimator('FM',d)
    if h in ('Gaussian','GMM4'):return Density(d,1 if h=='Gaussian' else 4)
    return Alternative(d,h)

class Teacher(nn.Module):
    @nn.compact
    def __call__(self,c,q):
        z=j.tanh(nn.Dense(8)(nn.relu(nn.Dense(64)(c))))
        x=j.concatenate([z,q],-1)
        for _ in range(2):x=nn.relu(nn.Dense(128)(x))
        return z,j.tanh(nn.Dense(2)(x))

class Decode(nn.Module):
    d:int
    @nn.compact
    def __call__(self,z):
        for _ in range(2):z=nn.relu(nn.Dense(64)(z))
        return nn.Dense(self.d)(z)

def teacher_code(game,p,z):
    if game.e==81:return Teacher().apply(p,z,j.zeros((len(z),7)))[0]
    from commit_dark import T
    return T.encode_context(game.ctrl,z,game.cfg)

def root(game,tag):return modeldir(E,game.s)/(TASK[game.e]+tag+'.msgpack')

def train(dest,init,loss,data,aux=False):
    if dest.with_suffix('.json').exists():return load_model(dest,PLAN)
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
    @jax.jit
    def block(p,state,data,indices):
        def step(carry,i):
            p,state=carry
            val,grad=jax.value_and_grad(loss)(p,data,i)
            updates,state=opt.update(grad,state,p)
            return (optax.apply_updates(p,updates),state),(val,optax.global_norm(grad))
        return jax.lax.scan(step,(p,state),indices)
    start=time.monotonic()
    rows=[]
    p,state=init,opt.init(init)
    for i in range(100,2001,100):
        guard()
        (p,state),(vals,norm)=block(p,state,data,j.arange(i-100,i))
        lossval=float(vals.mean())
        assert np.isfinite(lossval) and np.isfinite(float(norm.max()))
        rows.append({'train/updates':i,'train/loss':lossval,'train/clip_fraction':float((norm>1).mean()),'train/seconds':time.monotonic()-start})
        write(dest.with_suffix('.progress'),rows=rows)
        if i==2000 or (not aux and i%500==0):
            save_model(dest if i==2000 else dest.with_name(dest.stem+str(i)+'.msgpack'),p,rows,PLAN)
    note('trained',dest.name,rows[-1])
    return p

def auxiliary(g,data):
    e,s=g.e,g.s
    _,q,y,c,lo,end=data
    p=None
    if e==81:
        tc=Teacher()
        def bc(w,b,i):
            q,y,c,lo,end=b
            a,t=jax.random.split(key(s,i+300))
            r=jax.random.randint(a,(64,),0,len(c))
            ts=jax.random.randint(t,(64,),lo[r],end[r])
            return j.square(tc.apply(w,c[r],q[r,ts])[1]-y[r,ts]).mean()
        p=train(root(g,'TeacherBC'),tc.init(key(s,912),c[:1],q[:1,0]),bc,(q,y,c,lo,end),True)
    z=teacher_code(g,p,c)
    assert z.shape==(len(c),DIMS[e]['Teacher'])
    center,scale=z.mean(0),j.maximum(z.std(0),1e-4)
    write(root(g,"Standard").with_suffix(".npz"),center=np.asarray(center),scale=np.asarray(scale))
    z=(z-center)/scale
    decoder=Decode(g.d)
    def mse(w,b,i):
        z,c=b
        rows=jax.random.randint(key(s,i+13000),(64,),0,len(c))
        return j.square(decoder.apply(w,z[rows])-c[rows]).mean()
    train(root(g,'Decoder'),decoder.init(key(s,913),z[:1]),mse,(z,c),True)
    return z

def code(g,v,c):
    if v=='Full':return c
    if g.e==80:return c[:,:DIMS[g.e][v]]
    if v=='Goal':return c[:,3:]
    if v=='Scalar':return j.stack([.6*(j.argmax(c[:,:3],1)-1),c[:,3]],1)
    if v=='Gain':return j.concatenate((c,j.asarray(g.sets['train']['world'][:,2:3])),1)
    raise ValueError(v)

def fit(e,s):
    guard()
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    g=Game(e,s)
    data=archive(g)
    base=json.loads(file(e,s,'Full','Gaussian').with_suffix('.input.json').read_text())
    sha=hashlib.sha256()
    for a in data:sha.update(np.ascontiguousarray(a))
    note('archive',e,s,sha.hexdigest(),base['sha256'])
    assert sha.hexdigest()==base['sha256']
    data=jax.device_put(data)
    modeldir(E,s).mkdir(parents=True,exist_ok=True)
    x,mask,_,target,_=sample(data,key(s,500),8)
    w=Memory().init(key(s,51),x)
    mem=encode(w,x)
    shared=None
    for v,h in arms(e):
        d=DIMS[e][v]
        if v=='Teacher' and h=='Gaussian':z=auxiliary(g,data)
        if v!='Teacher':z=code(g,v,data[3])
        assert z.shape==(len(data[3]),d) and np.isfinite(np.asarray(z)).all()
        ds=(*data[:3],z,*data[4:])
        est=net(e,v,h)
        args=(mem,mask,key(s,500))
        y0=sample(ds,key(s,500),8)[3]
        init=est.init(key(s,52),*args,target=y0,x=x)['params']
        parts={k:a for k,a in init.items() if k!='out'}
        check=hashlib.sha256(b''.join(np.asarray(a).tobytes() for a in jax.tree.leaves((w,parts)))).hexdigest()
        common=(w,parts['query'],parts['read'],parts['velocity'])
        if shared is None:shared=common
        jax.tree.map(np.testing.assert_array_equal,jax.device_get(shared),jax.device_get(common))
        dest=file(e,s,v,h)
        if v=='Full':
            assert check==base['shared_init']
            if h=='Gaussian':
                lhs=est.apply({'params':init},*args,target=y0)
                rhs=Alternative(d,'Beta00').apply({'params':init},*args,target=y0)
                np.testing.assert_allclose(lhs,rhs,rtol=1e-5)
            if h in HEADS:
                load_model(dest,OLD)
                continue
        def loss(p,b,i):
            a,m,_,y,_=sample(b,key(s,i+300),min(g.k*g.h,b[0].shape[1]),j.int32(len(b[0])))
            return est.apply(p['est'],encode(p['estmem'],a),m,key(s,i+7000),target=y,x=a)
        p=train(dest,dict(estmem=w,est={'params':init}),loss,ds)
        write(dest.with_suffix('.input.json'),sha256=base['sha256'],shared_init=check,
              targets=d,n_params=sum(a.size for a in jax.tree.leaves(p)),n_steps=base['n_steps'],
              protocol=digest(PLAN),seed=s,kind=h,context=v)
if __name__=='__main__':fit(int(sys.argv[2]),int(sys.argv[1])%100)
