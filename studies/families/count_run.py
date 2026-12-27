"""Rerun all budgets, including N32 and the two direct policies, on new maps."""
import sys
import jax
import numpy as np
from count_spec import (ID,DARK,SEEDS,SPLITS,EVAL,PLAN,CELLS,guard,read,save,modeldir,
                        note,digest,priors,check_choice,file)
from control_run import Game,params
from prefix_model import Agent
from prefix_run import load_model
from partial_agent import Partial
from partial_spec import PLAN as EST
from budget_run import Budget
from aggregation_model import get_data
from reward_transfer import route

def route_setup(g,s):
    net,codes,_,_=get_data(s)
    for sp in SPLITS:
        g.sets[sp]=route(EVAL,sp)
        for old in [g.sets['train']]+[route(i,sp) for i in (2026123147,2026123152,2026123155,2026123156)]:
            assert set(map(bytes,g.sets[sp]['world'])).isdisjoint(map(bytes,np.asarray(old['world'],'f')))
    return Budget,14,4,dict(actor=params(93,s,'Adapt'),net=net),codes

def extract(pair,n):
    y,a,e,t=np.split(pair,[2,130,258],axis=-1)
    a,e=[v.reshape(256,20,64,2) for v in (a,e)]
    assert (e[:,:,n:]==2).all()
    return dict(selected=y,draws=a[:,:,:n],errors=e[:,:,:n],ties=t[:,:,:n].astype(bool))

def evaluate(s):
    guard()
    assert s in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    env=80 if DARK else 81
    g=Game(env,s)
    if DARK:
        from count_dark import setup,extract as unpack
    else:
        setup,unpack=route_setup,extract
    cls,width,dim,shared,codes=setup(g,s)
    bank=codes[np.arange(len(codes))%128<112]
    assert len(bank)==336
    fixed=[priors(bank,s,sid) for sid in range(2)]
    static=g.make_roll(cls(g,None,width),False)
    direct=g.make_roll(Agent('DPT',g.d,g.a,True,1500),False)
    last=None
    for m,n in CELLS:
        if last!=m:
            if not n:
                run=direct
                theta=load_model(modeldir(env,s)/(m+'.msgpack'))
            elif m in fixed[0]:
                run=static
            else:
                run=g.make_roll(cls(g,Partial(m,dim,False),width),False)
                theta=dict(shared,seed=s,est=load_model(modeldir(138 if DARK else 137,s)/('Fit'+m+'.msgpack'),EST))
            last=m
        for sid,sp in enumerate(SPLITS):
            guard()
            dest=file(s,m,n,sp)
            if dest.with_suffix('.sha').exists():
                assert read(dest)['protocol']==digest(PLAN)
                continue
            if m in fixed[sid]:theta=dict(shared,draws=fixed[sid][m])
            r,c,hit,l,*data=run(theta,sp,np.arange(256),20,n,EVAL+sid)
            assert np.array_equal(r,hit) and (c>=0).all() and (c<=(5 if DARK else 1)*l).all()
            assert r.shape==(256,20) and (l>0).all() and (l<=75).all()
            extra={}
            if n:
                pair,tok=data
                assert np.isfinite(pair).all() and np.isfinite(tok).all()
                np.testing.assert_array_equal(tok[...,-1].sum(2),r)
                np.testing.assert_array_equal(tok[...,-3].sum(2),c)
                extra=unpack(pair,n)
                check_choice(extra['draws'],extra['errors'],extra['selected'],n)
            scene=dict(g.sets[sp])
            scene['budget']=np.broadcast_to(scene['budget'][:,None],r.shape) if DARK else np.zeros_like(r)
            save(dest,reward=r,cost=c,length=l,seed=s,method=m,count=n,split=sp,
                 eval_seed=EVAL,protocol=digest(PLAN),**extra,**scene)
            note(ID,s,m,n,sp,'saved')

if __name__=='__main__':evaluate(int(sys.argv[1]))
