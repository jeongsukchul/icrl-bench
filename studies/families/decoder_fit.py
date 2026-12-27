"""E126. Train decoders on train-world transitions and frozen expert queries only."""
import sys, time, json, hashlib
import numpy as np
import jax
import jax.numpy as j
import optax
from flax import linen as nn
from decoder_spec import *
from vae_fit import Codec, optimizer, normalize, fit_group
from prefix_world import Game, key
from prefix_run import archive, load_model, save_model

def mlp(out):
    return nn.Sequential([nn.Dense(128),nn.silu,nn.Dense(128),nn.silu,nn.Dense(out)])

class Decoder(nn.Module):
    d:int
    def setup(self):
        self.enc=mlp(self.d*2)
        self.xy=mlp(2)
        self.events=mlp(2)
        self.act=mlp(2)
        self.dec=mlp(self.d)
    def posterior(self,c):
        mu,lv=j.split(self.enc(c),2,-1)
        return mu,lv.clip(-12,4)
    def __call__(self,c,r,q,a,xy,obs):
        mu,lv=self.posterior(c)
        z=mu+j.exp(.5*lv)*jax.random.normal(r,mu.shape)
        qa=j.concatenate((q,a,z),-1)
        return (self.xy(qa), self.events(j.concatenate((qa,xy),-1)),
                self.act(j.concatenate((obs,z),-1)), self.dec(z),
                .5*(j.exp(lv)+mu**2-1-lv).mean())

class Readout(nn.Module):
    d:int
    def setup(self):
        self.coord=mlp(self.d)
        self.act=mlp(2)
    def decode(self,z):return self.coord(z)
    def action(self,z,q):return self.act(j.concatenate((q,z),-1))
    def __call__(self,z,q):return self.decode(z),self.action(z,q)

def teacher(g,world):
    if g.e==81:
        def act(q,i):
            x=q[:,:2]
            left=x[:,0]<.5
            goal=world[i]
            dest=j.stack((j.where(left,.5,1.),j.where(left,.6*(goal[:,0]-1),goal[:,1])),1)
            delta=dest-x
            return delta/j.maximum(.055*goal[:,2],j.linalg.norm(delta,axis=1))[:,None]
    else:
        from commit_dark import T
        z=T.encode_context(g.ctrl,g.dp.context(world),g.cfg)
        def act(q,i):
            return j.tanh(T.action_from_code(g.ctrl,q[:,:26],z[i],g.cfg)[0])
    return act

def mse(x,y):return j.square(x-y).mean()
def difference(x):return x[:32]-x[32:]
def rows(cs,i,n,length):
    # Same 64 independent task draws as E125. Pair the first and last halves.
    ix=jax.random.randint(key(cs,i+50),(64,),0,n)
    t=jax.random.randint(key(cs,i+10050),(64,),0,length[ix])
    return ix,t

def query_pool(cs,i,q,length):
    k,t=rows(cs+4000,i,len(q),length)
    return j.tile(q[k[:32],t[:32]],(2,1))

def train(g,data,sha,design=None):
    from decoder_spec import CODECS, CASES, PLAN, file, guard
    if design is not None:
        CODECS=CASES=design.NEW
        PLAN, file, guard=design.PLAN, design.file, design.guard
    e,s=g.e,g.s
    cs=s+1000
    x,q,y,c,_,length=data
    n,d=c.shape
    world=j.asarray(g.sets['train']['world'])
    expert=teacher(g,world)
    idx=j.arange(n)
    ts=length//2
    np.testing.assert_allclose(expert(q[idx,ts],idx),y[idx,ts],atol=2e-5)
    # Ignore roll-wrapped final DarkPoint feedback if no next frame exists.
    if e==80:
        assert np.all(np.asarray(x[idx,length-1,-7:])==0)
        length=length-1
        assert not bool(j.any((j.arange(x.shape[1])<length[:,None])&j.all(x[:,:,-7:]==0,axis=-1)))
    valid=j.arange(x.shape[1])[None,:]<length[:,None]
    evt=j.stack((x[:,:,-1]>0,x[:,:,-3]>0),-1).astype(j.float32)
    freq=((evt*valid[:,:,None]).sum(1)/length[:,None]).mean(0)
    assert np.all((np.asarray(freq)>0)&(np.asarray(freq)<1))
    note('train event rates',e,s,freq)
    net=Decoder(d)
    opt=optimizer()
    p=net.init(key(cs,12),c[:1],key(cs,13),q[0,:1],y[0,:1],y[0,:1],q[0,:1])
    base=load_model(file(e,s,'Coord','Codec'),previous.PLAN)
    coord=Codec(d,d)
    orig=coord.init(key(cs,12),c[:1],key(cs,13),1.)
    for a,b in zip(jax.tree.leaves(p['params']['enc']),jax.tree.leaves(orig['params']['enc']),strict=True):
        np.testing.assert_array_equal(a,b)
    def step(state,i):
        ix,t=rows(cs,i,n,length)
        qi=q[ix,t]
        a=x[ix,t,-7:-5]
        xy=x[ix,t,-5:-3]
        labels=evt[ix,t]
        weights=.5/j.where(labels>0,freq,1-freq)
        # Context-independent matched observations, never use actions from different q.
        obs=query_pool(cs,i,q,length)
        truth=expert(obs,ix)
        def one(state,arm):
            p,st=state
            def loss(params):
                nxt,ev,act,rec,kl=net.apply(params,c[ix],key(cs,i+5000),qi,a,xy,obs)
                transition=mse(nxt,xy)
                reward,cost=(weights*optax.sigmoid_binary_cross_entropy(ev,labels)).mean(0)
                var=(transition+reward)/2
                event=(transition+reward+cost)/3
                absolute=mse(act,truth)
                delta=.5*mse(difference(act),difference(truth))
                coord_loss=mse(rec,c[ix])
                joint=(event+delta)/2
                if design is None:
                    obj=j.stack([var,event,absolute,delta,joint,(joint+coord_loss)/2])[arm]
                else:
                    obj=design.objective(arm,coord_loss,event,absolute)
                return obj+.01*kl,j.stack([obj,kl,transition,reward,cost,absolute,delta,coord_loss])
            (val,diag),grad=jax.value_and_grad(loss,has_aux=True)(p)
            upd,st=opt.update(grad,st,p)
            return (optax.apply_updates(p,upd),st),j.concatenate((val[None],diag))
        return jax.vmap(one)(state,j.arange(len(CODECS)))
    @jax.jit
    def block(state,steps):return jax.lax.scan(step,state,steps)
    def fit(initial,variants,fn,h,metrics):
        paths=[file(e,s,v,h) for v in variants]
        # Committed models are immutable. Refuse partial groups to prevent mixed targets.
        if any(p.exists() or p.with_suffix('.json').exists() for p in paths):
            loaded=[load_model(p,PLAN) for p in paths]
            return jax.tree.map(lambda *a:j.stack(a),*loaded)
        ps=jax.tree.map(lambda a:j.stack([a]*len(variants)),initial)
        state=ps,jax.vmap(opt.init)(ps)
        logs=[[] for _ in variants]
        start=time.monotonic()
        for i in range(100,4001,100):
            guard()
            state,vals=fn(state,j.arange(i-100,i))
            v=np.asarray(vals.mean(0))
            assert np.isfinite(v).all()
            for log,row in zip(logs,v):
                log.append({'train/updates':i,'train/group_seconds':time.monotonic()-start,
                           **{'train/'+k:float(x) for k,x in zip(metrics,row,strict=True)}})
        for i,v in enumerate(variants):
            save_model(file(e,s,v,h),jax.tree.map(lambda a:a[i],state[0]),logs[i],PLAN)
        note('finished',e,s,h,round(time.monotonic()-start,1))
        return state[0]
    pcs=fit(p,CODECS,block,'Codec',['loss','reconstruction','kl','xy','reward','cost','absolute','difference','coordinate'])
    targets={}
    for k,v in enumerate(CASES):
        if v=='Coord':
            mu,lv=coord.apply(base,c,method=coord.posterior)
        else:
            mu,lv=net.apply(jax.tree.map(lambda a:a[CODECS.index(v)],pcs),c,method=net.posterior)
        z,meta=normalize(mu)
        targets[v]=z
        if v=='Coord':
            with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:
                for field in meta:np.testing.assert_allclose(meta[field],f[field],rtol=1e-5,atol=1e-6)
        elif file(e,s,v,'Norm').with_suffix('.npz').exists():
            with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:
                assert f['protocol']==digest(PLAN) and f['sha']==sha
                for field in meta:np.testing.assert_array_equal(meta[field],f[field])
        else:
            write(file(e,s,v,'Norm').with_suffix('.npz'),protocol=digest(PLAN),sha=sha,
                  active=np.asarray(mu.std(0)>.1),kl=np.asarray(.5*(j.exp(lv)+mu**2-1-lv).mean(0)),
                  event_rates=np.asarray(freq),**meta)
    # Detached, equally fitted measurement heads. No gradients to the codecs.
    codes=j.stack(list(targets.values()))
    read=Readout(d)
    def probe_step(state,i):
        ix,_=rows(cs+2000,i,n,length)
        obs=query_pool(cs+2000,i,q,length)
        truth=expert(obs,ix)
        def one(state,z):
            p,st=state
            def loss(params):
                rec,pred=read.apply(params,z[ix],obs)
                l1,l2=mse(rec,c[ix]),mse(pred,truth)
                return l1+l2,j.stack([l1,l2])
            (val,diag),grad=jax.value_and_grad(loss,has_aux=True)(p)
            upd,st=opt.update(grad,st,p)
            return (optax.apply_updates(p,upd),st),j.concatenate((val[None],diag))
        return jax.vmap(one)(state,codes)
    @jax.jit
    def probe_block(state,steps):return jax.lax.scan(probe_step,state,steps)
    fit(read.init(key(cs,22),c[:1],q[0,:1]),CASES,probe_block,'Readout',['loss','coordinate','absolute'])
    return targets

def run(e,s,design=None):
    from decoder_spec import E, CODECS, file, guard, PLAN
    if design is not None:
        E, CODECS, file, guard, PLAN=design.E, design.NEW, design.file, design.guard, design.PLAN
    guard()
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    modeldir(E,s).mkdir(parents=True,exist_ok=True)
    g=Game(e,s)
    data=archive(g)
    sha=hashlib.sha256()
    for a in data:sha.update(np.ascontiguousarray(a))
    sha=sha.hexdigest()
    for h in HEADS:
        assert sha==json.loads(file(e,s,'Coord',h).with_suffix('.input.json').read_text())['sha256']
    note('archive',TASK[e],s,sha)
    data=jax.device_put(data)
    targets=train(g,data,sha,design)
    # Independent query bank for all worlds. Held-out labels are used for scoring only.
    query=query_pool(s+11000,1,data[1],data[-1]-int(e==80))[:16]
    for sp in SPLITS:
        with np.load(raw(125,s,name(e,'VAE','Gaussian'),sp)) as f:
            w=j.asarray(f['ASTEROIDFull_worlds'])
        act=teacher(g,w)
        labels=jax.vmap(lambda obs:act(j.broadcast_to(obs,(256,len(obs))),j.arange(256)))(query)
        write(modeldir(E,s)/(TASK[e]+sp+'.npz'),world=np.asarray(w),query=np.asarray(query),
              truth=np.asarray(labels.swapaxes(0,1)),protocol=digest(PLAN))
    for h in HEADS:fit_group(e,s,h,CODECS,data,targets,sha,file=file,width=width,guard=guard,plan=PLAN)
    note('fit complete',e,s)
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1])%100)
