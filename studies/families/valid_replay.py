"""E160 raw Gaussian parity check on E159's original 256-lane batch."""
import jax
import jax.numpy as j
from valid_spec import *
from valid_agent import ScoreAgent
from prefix_run import load_model
from control_run import Game,params
from partial_agent import Partial
from partial_spec import PLAN as EST
from count_spec import EVAL

def replay():
    guard()
    assert ES==EVAL and jax.default_backend()=='gpu' and len(jax.devices())==1
    s,m,n,sp=42,'Gaussian',4,'ID'
    old=previous(s,m,n,sp)
    large=read(path(s,(m,n,'Raw','AllMax'),sp))
    g=Game(80,s)
    g.sets[sp]=dict(world=old['world'],budget=old['budget'][:,0],keys=old['keys'])
    run=g.make_roll(ScoreAgent(g,Partial(m,18,False),n),False)
    theta=dict(seed=s,actor=params(92,s,'Adapt'),rules=j.arange(1),
               net=load_model(modeldir(159,s)/'FitEvidence.msgpack',out(159)/'registered.md'),
               est=load_model(modeldir(138,s)/('Fit'+m+'.msgpack'),EST))
    r,c,h,l,tr,tok=run(theta,sp,np.arange(256),20,0,ES)
    assert np.array_equal(r,h)
    sel=tr[...,:18]
    draws=tr[...,24:24+n*18].reshape(256,20,n,18)
    events=tok[...,[12,13,-5,-4,-1,-3]]
    comparison={}
    for name,ref in [('E159_256',old),('E160_768',large)]:
        rec={}
        for k,x in dict(selected=sel,draws=draws,events=events,reward=r,cost=c,length=l).items():
            if k not in ref:continue
            delta=abs(x.astype(float)-ref[k]).reshape(256,20,-1)
            rec[k]=dict(count=int(delta.any(-1).sum()),episode1=int(delta[:,0].any(-1).sum()),
                        first_max=float(delta[:,0].max()),max=float(delta.max()))
        comparison[name]=rec
    dev=abs(events[:,0].astype(float)-large['events'][:,0]).max((0,2))
    comparison['first_episode_max_deviation_by_step']=dev.tolist()
    write(D/'batch_check.json',**comparison)
    print(comparison,flush=True)

if __name__=='__main__':replay()
