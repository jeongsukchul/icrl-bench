"""Each N runs its own full rollout. No logged history is spliced across budgets."""
import sys
import jax
import jax.numpy as j
import numpy as np
from aggregation_model import get_data, inputs, Events
from budget_spec import (SEEDS,SPLITS,EVAL,PLAN,SOURCES,REPLAY,guard,read,save,modeldir,
                         note,digest,priors,check_choice,file)
from control_run import Controller, features, Game, params
from prefix_run import load_model
from partial_agent import Partial, public
from partial_spec import PLAN as EST
from transfer_outcome_agent import Attempts
from reward_transfer import route


def max_error(net,x,lengths,draws,count):
    xy,events=inputs(x)
    valid=j.arange(75)<lengths[...,None]
    def error(i,value):
        z=j.broadcast_to(value[:,None,None,:],(*xy.shape[:3],value.shape[-1]))
        logit=Events().apply(net[str(i)],xy,z)[...,i]
        return j.where(valid,j.abs(events[...,i]-jax.nn.sigmoid(logit)),0.).max(2).max(1)
    gates=jax.lax.map(lambda v:error(0,j.broadcast_to(v,(len(x),3))),j.eye(3)).T
    gate=gates[j.arange(len(x))[:,None],draws[...,0].astype(int)]
    def body(i,out):
        return out.at[:,i].set(error(1,draws[:,i,1:]))
    goal=jax.lax.fori_loop(0,count,body,j.zeros_like(gate))
    return j.where(j.arange(64)[None,:,None]<count,j.stack([gate,goal],-1),2.)


class Budget(Attempts):
    def init(self,n):
        x,_,l,last=super().init(n)
        return x,j.zeros((n,20,322)),l,last

    def act(self,p,state,q,rng,ep,mode):
        x,trace,l,last=state
        def propose(_):
            if self.est is None:
                draws=p['draws'][:,ep]
                ties=j.zeros(draws.shape[:2])
            else:
                data=public(81,x,l,j.full((len(x),),ep),None)
                base=jax.random.fold_in(rng,p['seed'])
                def block(k):
                    keys=jax.random.split(k,32)
                    return jax.vmap(lambda a:self.est.apply(p['est'],data,0,a),out_axes=1)(keys)
                first=block(base)
                second=jax.lax.cond(mode>32,lambda _:block(jax.random.fold_in(base,157)),
                                    lambda _:j.zeros_like(first),None)
                z=j.concatenate([first,second],1)
                gates=z[...,:3]
                ties=((gates==gates.max(-1,keepdims=True)).sum(-1)>1).astype(j.float32)
                draws=j.stack([gates.argmax(-1),z[...,3]],-1)
            e=max_error(p['net'],x,l,draws,mode)
            ok=e<=.5
            ix=j.where(ok.any(1),ok.argmax(1),e.argmin(1))
            chosen=j.take_along_axis(draws,ix[:,None],axis=1)[:,0]
            return j.concatenate([chosen,draws.reshape(len(x),-1),e.reshape(len(x),-1),ties],-1)
        pair=jax.lax.cond(ep==last,lambda _:trace[:,ep],propose,None)
        z=j.concatenate([jax.nn.one_hot(pair[:,0].astype(int),3),pair[:,1:2]],1)
        return Controller(81).apply(p['actor'],features(81,q,z)),pair


def evaluate(s):
    guard()
    assert s in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    g=Game(81,s)
    net,codes,_,_=get_data(s)
    bank=codes[np.arange(len(codes))%128<112]
    assert bank.shape==(336,2)
    fixed={}
    for sid,sp in enumerate(SPLITS):
        g.sets[sp]=route(EVAL,sp)
        fixed[sp]=priors(bank,s,sid)
    common=dict(actor=params(93,s,'Adapt'),net=net)
    static=g.make_roll(Budget(g,None,14),False)
    runners={}; weights={}
    for m in SOURCES:
        if m in SOURCES[:2]:
            runners[m]=static
        else:
            runners[m]=g.make_roll(Budget(g,Partial(m,4,False),14),False)
            weights[m]=dict(common,seed=s,est=load_model(modeldir(137,s)/('Fit'+m+'.msgpack'),EST))

    def run(m,n,sid,sp):
        guard()
        dest=file(s,m,n,sp)
        if n!=32 and dest.with_suffix('.sha').exists():
            assert read(dest)['protocol']==digest(PLAN)
            return
        theta=weights[m] if m in weights else dict(common,draws=fixed[sp][m])
        r,c,hit,l,pair,tok=runners[m](theta,sp,np.arange(256),20,n,EVAL+sid)
        assert np.array_equal(r,hit) and np.isin(c,[0,1]).all()
        assert r.shape==(256,20) and (l>0).all() and (l<=75).all()
        assert np.isfinite(pair).all() and np.isfinite(tok).all()
        np.testing.assert_array_equal(tok[...,-1].sum(2),r)
        np.testing.assert_array_equal(tok[...,-3].sum(2),c)
        y,a,e,t=np.split(pair,[2,130,258],axis=-1)
        a,e=[v.reshape(256,20,64,2) for v in (a,e)]
        assert (e[:,:,n:]==2).all()
        a,e=a[:,:,:n],e[:,:,:n]
        check_choice(a,e,y,n)
        fields=dict(reward=r,cost=c,length=l,budget=np.zeros_like(r),selected=y,draws=a,
                    errors=e,ties=t[:,:,:n].astype(bool),**g.sets[sp])
        if n==32:
            old=read(dest)
            for key,val in fields.items():
                if key=='errors': np.testing.assert_allclose(val,old[key],atol=1e-6,rtol=0)
                else: np.testing.assert_array_equal(val,old[key])
        else:
            save(dest,**fields,seed=s,method=m,count=n,split=sp,eval_seed=EVAL,protocol=digest(PLAN))
        note(157,s,m,n,sp,'replayed' if n==32 else 'saved')

    if s==42 and not REPLAY.exists():
        for m in SOURCES:
            for sid,sp in enumerate(SPLITS):run(m,32,sid,sp)
        REPLAY.write_text('E156 s42 ID/OOD, all five sources, exact draws, selection, length, return, cost, budget, gates and worlds. Errors tolerance 1e-6.\n')
    assert REPLAY.exists()
    for m in SOURCES:
        for n in (1,2,4,8,16,64):
            for sid,sp in enumerate(SPLITS):run(m,n,sid,sp)


if __name__=='__main__':evaluate(int(sys.argv[1]))
