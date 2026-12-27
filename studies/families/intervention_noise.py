"""Intervene on estimator randomness, never on the action RNG or observations."""
import jax
import jax.numpy as j
import numpy as np
from parity_run import Matched,encode,key,archive,load_model
from intervention_spec import *

def read(est,mem,mask):
    return est.read(j.broadcast_to(est.slots,(len(mem),4,32)),mem,mask)

def gaussian(est,h):
    mu,ls=j.split(est.net(h.reshape(len(h),-1)),2,-1)
    return mu[:,None], j.exp(j.clip(ls[:,None],-4.,1.))

def flow(est,h,eps):
    return jax.lax.fori_loop(0,16,lambda t,z:z+est.flow(h,z,j.full((*z.shape[:2],1),t/16.))/16,eps)

class Probe(Matched):
    noise_probe=True
    def __init__(self,g,kind,mode,es):
        super().__init__(g,kind)
        self.mode=mode
        # A fixed antithetic quadrature for both donor and recipient histories.
        eps=jax.random.normal(key(es,70001),(1,8,self.d))
        self.grid=j.concatenate([eps,-eps],1)

    def block(self,seed,n):
        return jax.random.normal(jax.random.split(key(seed,0))[0],(n,1,self.d))

    def center_scale(self,p,h):
        if self.kind=='Gaussian':
            return self.est.apply(p,h,method=gaussian)
        eps=j.broadcast_to(self.grid,(len(h),16,self.d))
        z=self.est.apply(p,h,eps,method=flow)
        return z.mean(1,keepdims=True),z.std(1,keepdims=True)

    def residual(self,p,h,mu,sd,u):
        if self.kind=='Gaussian':return sd*u
        return self.est.apply(p,h,u,method=flow)-mu

    def act(self,p,st,q,rng,ep,mode):
        r,a=jax.random.split(rng)
        mem,n=st
        mask=j.arange(self.length)[None]<n[:,None]
        u=jax.random.normal(r,(len(q),1,self.d))
        est=p['est']
        h=self.est.apply(est,mem,mask,method=read)
        mu,sd=self.center_scale(est,h)
        own=self.residual(est,h,mu,sd,u)
        used=sd
        if self.mode=='Mean':
            z=mu
            used=j.zeros_like(sd)
        elif self.mode=='Fixed':
            z=mu+self.residual(est,h,mu,sd,p['fixed'])
        elif self.mode=='Global':
            used=j.broadcast_to(p['rms'],sd.shape)
            z=mu+used*u
        elif self.mode=='Shuffle':
            # One independent train trajectory per evaluation lane and decision.
            bank=p['bank']
            donor=jax.random.randint(jax.random.fold_in(r,70002),(len(q),),0,64)
            step=n%20 if self.alchemy else j.zeros_like(n)
            other=bank[ep,donor,step]
            center,used=self.center_scale(est,other)
            z=mu+self.residual(est,other,center,used,u)
        elif self.mode=='Sample':
            z=mu+own
        else:raise ValueError(self.mode)
        logits=self.policy.apply(p['policy'],mem,mask,q,z)
        if self.alchemy:
            from official_env import mask as legal
            logits=j.where(legal(q),logits,-1e9)
        action=logits if self.policy.continuous else jax.random.categorical(a,logits)
        mse=lambda x:j.mean(x*x,axis=(1,2))
        outside=lambda x:j.mean((x<p['lo']-1e-5)|(x>p['hi']+1e-5),axis=(1,2))
        probe=j.stack([mse(sd),mse(used),mse(z-mu-own),outside(z),outside(mu+own)],1)
        return action,probe

def bank(i,s,g,p,ag):
    """Compress only the public train histories at the actual supervised queries."""
    if i==196:
        from replay195 import verify
        verify(s)
    else:
        x,q,_,_,_,length=archive(g)
    @jax.jit
    def project(x,t):
        mem=encode(p['polmem'],x)
        def one(t):
            valid=j.arange(mem.shape[1])[None]<t[:,None]
            return ag.est.apply(p['est'],mem,valid,method=read)
        return jax.lax.map(one,t.T).swapaxes(0,1)
    @jax.jit
    def variance(h):
        return ag.center_scale(p['est'],h)[1]**2
    blocks=[]
    for k in range(g.k):
        if i==196:
            with np.load(modeldir(177,s)/f'stage{k}.npz') as f:
                inp=f['0']
                times=f['4'].reshape(64,20)
            inp=np.pad(inp,((0,0),(0,200-inp.shape[1]),(0,0)))
        else:
            rng=np.random.default_rng([s,177,k])
            ids=rng.permutation(g.ntrain)[:64]
            ep=np.rint(q[ids,:,26 if i==197 else -2]*g.k).astype(int)
            valid=(np.arange(ep.shape[1])<length[ids,None])&(ep==k)
            assert valid.any(1).all()
            times=valid.argmax(1)[:,None]+(rng.random((64,1))*valid.sum(1)[:,None]).astype('i')
            inp=x[ids]
        blocks.append(project(j.asarray(inp),j.asarray(times)))
    donors=j.stack(blocks)
    var=j.stack([variance(block.reshape(-1,4,32)).mean(0) for block in blocks])
    return dict(bank=donors,rms=j.sqrt(var.mean(0)))

def reproduce(i,s,kind,g,p):
    """Use the unchanged inference graph, same seed and original batch boundaries."""
    e=BASE[i]
    ref=source(i,kind)
    path=modeldir(i,s)/(kind+'.validated')
    roll=g.make_roll(Matched(g,kind),False)
    refs={}
    for sp in splits(e):
        src=raw(ref,s,kind,sp)
        refs[sp]=digest(src)
        with np.load(src) as old:
            assert int(old['eval_seed'])==evaluation_seed(e)
            for j0 in range(0,g.n,128):
                ix=np.arange(j0,min(g.n,j0+128))
                r,c,y,l=roll(p,sp,ix,g.k,0,evaluation_seed(e)+j0)
                fields=dict(reward=r,success=y,length=l)
                if e==177:fields.update(g.extra)
                else:fields.update(cost=c)
                for name,arr in fields.items():
                    np.testing.assert_array_equal(old[name][ix],arr)
        note(i,s,kind,'reproduced',sp)
    return path,refs

def frozen(i,s,m,g):
    kind='Gaussian' if m.startswith('Gaussian') else 'FM'
    mode=m[len(kind):]
    ref=source(i,kind)
    ck=modeldir(ref,s)/(kind+'.msgpack')
    par=load_model(ck,plan_for(ref))
    agent=Probe(g,kind,mode,evaluation_seed(BASE[i]))
    dest=modeldir(i,s)
    cal=dest/(kind+'-calibration.npz')
    mark=dest/(kind+'.validated')
    if mode=='Mean' and not mark.exists():
        _,refs=reproduce(i,s,kind,g,par)
        data=bank(i,s,g,par,agent)
        if kind=='FM':
            # Diagnostic only. The second grid never enters the policy.
            alt=Probe(g,kind,'Mean',evaluation_seed(BASE[i])+1)
            @jax.jit
            def compare(h):
                a=agent.center_scale(par['est'],h)[0]
                b=alt.center_scale(par['est'],h)[0]
                return j.mean((a-b)**2)
            gaps=[float(compare(row.reshape(-1,4,32))) for row in data['bank']]
            write(dest/'centers.json',rms=float(np.sqrt(np.mean(gaps))),mse_by_episode=gaps)
        write(cal,**{k:np.asarray(v) for k,v in data.items()})
        write(mark,sources=refs,weights=digest(ck),cal=digest(cal))
    meta=json.loads(mark.read_text())
    assert meta['weights']==digest(ck) and meta['cal']==digest(cal)
    with np.load(cal) as f:par.update({k:j.asarray(f[k]) for k in f.files})
    z=np.asarray(g.target())
    par.update(lo=j.asarray(z.min(0)),hi=j.asarray(z.max(0)))
    return agent,par
