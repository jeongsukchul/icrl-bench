"""P1. Keep causal transition keys unchanged. Extend the current policy query only."""
import json
import numpy as np
import jax
import jax.numpy as j
from evidence_spec import *
from evidence_agent import DirectMemory,augment
from prefix_run import train,archive
from partial_agent import Partial,public
from control_run import Controller,features
from transfer_outcome_agent import Attempts

def memory_train(i,g):
    from evidence_run import run_eval,count
    g.protocol=PLAN
    g.check=lambda:check(i)
    d=modeldir(i,g.s)
    archive_data=archive(g)
    ag=DirectMemory(g)
    runner=g.make_roll(ag,False)
    for m in MEM:
        counts=[0,0,0]
        def add(piece,record=True):
            x,q,y,z,lo,end=piece
            t=np.arange(x.shape[1])
            ext=augment(g.e,g.k,x,q,t<end[:,None])
            assert ext.shape[-1]==q.shape[-1]+2*g.d and np.isfinite(ext).all()
            if record:
                live=(t<end[:,None])&(t>=lo[:,None])
                counts[0]+=int((live&ext[...,-g.d:].any(-1)).sum())
                counts[1]+=int(live.sum())
                counts[2]+=int(end.sum())
                write(d/(m+'.exposure'),known=counts[0],labels=counts[1],queries=counts[2])
            return (x,ext,y,z,lo,end)
        path=d/(m+'.msgpack')
        if not path.with_suffix('.json').exists():
            init=add(archive_data,m=='DPTMemory')
        else:init=None
        par=train(g,ag,'Memory',init,m[:-6],{},save_dir=d,prepare_piece=add)
        info=json.loads(path.with_suffix('.json').read_text())
        seen=json.loads((d/(m+'.exposure')).read_text())
        assert seen['labels']==info['rows'][-1]['train/labels']
        note('trained',i,g.s,m,seen,count(par))
        run_eval(i,g,m,runner,par)

class ActionNoise(Attempts):
    """Match total conditional dispersion after clipping or softmax. Never use FM's mean action."""
    compact_attempts=True
    trace_stats=True
    samples=32
    def init(self,n):
        a,b,c,d=super().init(n)
        return a,b,c,d,j.zeros((n,self.samples+1,self.d))
    def act(self,p,state,q,rng,ep,mode):
        x,z,length,last,stored=state
        noise,ak=jax.random.split(rng)
        def sample(_):
            data=public(self.e,x,length,j.full((len(q),),ep),None)
            point=self.est.apply(p['point'],data,1,noise)
            def draw(key):return Partial('FM',self.d,False).apply(p['fm'],data,1,key)
            codes=jax.vmap(draw)(jax.random.split(noise,self.samples)).swapaxes(0,1)
            bank=j.concatenate([point[:,None,:],codes],1)
            if self.e==81:bank=bank.at[:,:,:3].set(jax.nn.one_hot(bank[:,:,:3].argmax(-1),3))
            return bank
        bank=jax.lax.cond(ep==last,lambda _:stored,sample,None)
        def policy(code):return Controller(self.e).apply(p['actor'],features(self.e,q,code))
        acts=jax.vmap(policy,in_axes=1,out_axes=1)(bank)
        cont=self.e in CONT
        def transform(v):return v.clip(-1,1) if cont else jax.nn.softmax(v,axis=-1)
        def variance(y):return transform(y).var(1).sum(-1)
        target=variance(acts[:,1:])
        # Equal noise for the whole episode, state-dependent scale. Antithetic calibration.
        r=jax.random.normal(jax.random.fold_in(p['nkey'],ep),(len(q),self.samples//2,acts.shape[-1]))
        r=j.concatenate([r,-r],1)
        def estimates(scale):return acts[:,:1]+r*scale[:,None,None]
        def step(_,lohi):
            lo,hi=lohi
            mid=(lo+hi)*.5
            below=variance(estimates(mid))<target
            return j.where(below,mid,lo),j.where(below,hi,mid)
        _,scale=jax.lax.fori_loop(0,15,step,(j.zeros_like(target),j.full_like(target,8. if cont else 64.)))
        trials=estimates(j.where(target<1e-10,0.,scale))
        actual=variance(trials)
        a=transform(trials[:,0]) if cont else jax.random.categorical(ak,trials[:,0])
        # Preserve a fixed-size trace for both JAX and Reacher. The cached bank is in state.
        stats=j.zeros((len(q),2*self.d)).at[:,0].set(target).at[:,1].set(actual)
        return a,(stats,bank)
    def update(self,p,state,ep,tok,valid,success,proposal):
        stats,bank=proposal
        return (*super().update(p,state[:4],ep,tok,valid,success,stats),bank)

def noise_roll(i,g,width,actor,models):
    from evidence_run import run_eval
    ag=ActionNoise(g,Partial('Point',g.d,False),width)
    runner=g.make_roll(ag,False)
    def invoke(p,sp,ix,k,mode,seed):
        return runner(dict(**p,nkey=jax.random.PRNGKey(seed)),sp,ix,k,mode,seed)
    run_eval(i,g,'PointNoise',invoke,dict(point=models['Point'],fm=models['FM'],actor=actor),kind='noise')
