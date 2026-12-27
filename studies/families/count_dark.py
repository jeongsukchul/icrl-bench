"""Public event scoring for two blocks of DarkPoint context."""
import jax
import jax.numpy as j
import optax
import numpy as np
from common import write
from count_spec import EVAL,ID,PLAN,SPLITS,guard,digest,read,modeldir,out,note
from prefix_run import save_model,load_model
from control_run import Controller,features,params
from partial_agent import public
from transfer_outcome_agent import Attempts
from learned_evidence import Events

def signals(x):
    return x[...,[12,13,-5,-4]], (x[...,[-1,-3]]>0).astype(j.float32)

def predict(net,xy,z):
    goal=j.broadcast_to(z[...,:2],xy.shape[:-1]+(2,))
    # A single binary cost event for all hazards. No hazard labels or radii.
    hazards=z[...,2:].reshape(*z.shape[:-1],8,2)
    dist=j.square(xy[...,None,2:]-hazards).sum(-1)
    closest=j.take_along_axis(hazards,dist.argmin(-1)[...,None,None],-2)[...,0,:]
    return j.stack([Events().apply(net[str(i)],xy,c)[...,i] for i,c in enumerate((goal,closest))],-1)

def loss(net,x,z,y):
    return optax.sigmoid_binary_cross_entropy(predict(net,x,z),y).mean(0)

def fit(s,data):
    folder=modeldir(ID,s)
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/'FitEvidence.msgpack'
    if path.with_suffix('.json').exists():return load_model(path,PLAN)
    valid=np.arange(75)<data['length'][...,None]
    owners=np.nonzero(valid)[0]
    tr=owners%128<112
    codes=data['target'].astype('f')
    xy,events=signals(j.asarray(data['x'][valid]))
    x,z,y=xy[tr],j.asarray(codes[owners[tr]]),events[tr]
    key=jax.random.PRNGKey(159000+s)
    net={str(i):Events().init(jax.random.fold_in(key,i),x[:1],z[:1,:2]) for i in range(2)}
    opt=optax.adam(.002)
    @jax.jit
    def block(state,x,z,y,start):
        def step(c,i):
            p,st=c
            ix=jax.random.randint(jax.random.fold_in(key,i+100),(1024,),0,len(x))
            v,gr=jax.value_and_grad(lambda a:loss(a,x[ix],z[ix],y[ix]).mean())(p)
            delta,st=opt.update(gr,st,p)
            return (optax.apply_updates(p,delta),st),v
        return jax.lax.scan(step,state,start+j.arange(100))
    state=(net,opt.init(net))
    log=[]
    for start in range(0,4000,100):
        guard()
        state,ls=block(state,x,z,y,j.int32(start))
        log.append({'train/updates':start+100,'train/loss':float(ls.mean())})
        assert np.isfinite(log[-1]['train/loss'])
        if (start+100)%1000==0 and start<3900:
            save_model(path.with_stem('FitEvidence'+str(start+100)),state[0],log,PLAN)
    net=state[0]
    held=np.flatnonzero(np.arange(len(codes))%128>=112)
    alt=np.arange(len(codes))
    alt[held]=np.roll(held,1)
    ids=owners[~tr]
    val,swap=[np.asarray(loss(net,xy[~tr],j.asarray(codes[v]),events[~tr])) for v in (ids,alt[ids])]
    assert np.isfinite([val,swap]).all()
    log[-1].update({'validation/'+m+k:float(values[i]) for i,k in enumerate(('goal','hazards'))
                    for m,values in [('bce_',val),('shuffled_',swap)]})
    counts=valid[held].sum(2).cumsum(1)
    passes={}
    for label,v in [('true',held),('swap',alt[held])]:
        xh,yh=signals(j.asarray(data['x'][held]))
        prob=jax.nn.sigmoid(predict(net,xh,j.asarray(codes[v,None,None,:])))
        err=np.where(valid[held,...,None],np.abs(np.asarray(prob-yh)),0.).max(2)
        passes[label]=(np.maximum.accumulate(err,axis=1)[:,[0,4,19]]<=.5).mean(0).tolist()
    write(folder/'validation.json',held=len(held),passes=passes,train=int(tr.sum()),validation=val.tolist(),
          shuffled=swap.tolist(),held_rate=np.array(events[~tr].mean(0)).tolist())
    note('fit',s,log[-1])
    save_model(path,net,log,PLAN)
    return load_model(path,PLAN)

def setup(g,s):
    assert ID==159
    a=read(modeldir(131,s)/'attempts.npz')
    assert a['protocol']==digest(out(131)/'registered.md') and len(set(a['index']))==384
    np.testing.assert_allclose(a['target'],g.target()[a['index']],atol=1e-6)
    bank=a['target'].astype('f')
    previous=set(map(bytes,np.asarray(g.sets['train']['world'],'f')))
    for sid,sp in enumerate(SPLITS):
        previous.update(map(bytes,np.asarray(g.sets[sp]['world'],'f')))
        world,b,k=map(np.asarray,g.dp.scenarios(EVAL,11+sid,256,sp))
        previous.update(map(bytes,np.asarray(g.dp.scenarios(2026123131,11+sid,256,sp)[0],'f')))
        assert previous.isdisjoint(map(bytes,world)) and len(set(map(bytes,world)))==256
        previous.update(map(bytes,world))
        g.sets[sp]=dict(world=world,budget=b,keys=k)
    return Dark,34,18,dict(actor=params(92,s,'Adapt'),net=fit(s,a)),bank

class Dark(Attempts):
    compact_attempts=True
    def init(self,n):
        x,_,l,last=super().init(n)
        return x,j.zeros((n,20,1298)),l,last

    def act(self,p,state,q,rng,ep,mode):
        x,trace,l,last=state
        def propose(_):
            if self.est is None:
                draws=p['draws'][:,ep]
            else:
                data=public(80,x,l,j.full((len(x),),ep),None)
                base=jax.random.fold_in(rng,p['seed'])
                def block(k):
                    return jax.vmap(lambda a:self.est.apply(p['est'],data,0,a),out_axes=1)(jax.random.split(k,32))
                first=block(base)
                second=jax.lax.cond(mode>32,lambda _:block(jax.random.fold_in(base,159)),
                                    lambda _:j.zeros_like(first),None)
                draws=j.concatenate([first,second],1)
            xy,events=signals(x)
            valid=(j.arange(75)<l[...,None])[...,None]
            def score(i,errors):
                prob=jax.nn.sigmoid(predict(p['net'],xy,draws[:,i,None,None,:]))
                err=j.where(valid,j.abs(prob-events),0.).max((1,2))
                return errors.at[:,i].set(err)
            errs=jax.lax.fori_loop(0,mode,score,j.full((len(x),64,2),2.))
            ix=j.maximum(errs,.5).argmin(1)
            ids=j.arange(len(x))
            sel=j.concatenate([draws[ids,ix[:,0],:2],draws[ids,ix[:,1],2:]],-1)
            return j.concatenate([sel,draws.reshape(len(x),-1),errs.reshape(len(x),-1)],-1)
        pair=jax.lax.cond(ep==last,lambda _:trace[:,ep],propose,None)
        return Controller(80).apply(p['actor'],features(80,q,pair[:,:18])),pair

def extract(pair,n):
    y,a,e=np.split(pair,[18,1170],axis=-1)
    e=e.reshape(256,20,64,2)
    assert (e[:,:,n:]==2).all()
    return dict(selected=y,draws=a.reshape(256,20,64,18)[:,:,:n],errors=e[:,:,:n])
