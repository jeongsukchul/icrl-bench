"""E146 and E147 rollouts. No environment truth enters the intervention."""
import sys
import numpy as np
import jax
import jax.numpy as j
from p0_spec import *
from control_run import Game,Controller,features,params
from prefix_model import Agent
from prefix_run import load_model
from partial_agent import Partial,Roll,public
from reward_transfer import route
from route_evidence import infer,audit


class Decision:
    def apply(self,_,data,mode,key):
        past,valid,value,known=data
        hit=valid&(past[...,-1]>0)
        freeze=(mode==2)|(mode==3)
        after=(hit.cumsum(1)-hit)>0
        u=jax.random.uniform(key,(len(valid),2))
        g,y,mass,_,start,gap=infer(past,valid&~(freeze&after),u,intervals=True)
        mean=((start+.5*gap)*gap).sum(1)/mass
        buf=j.minimum(gap*.25,1.e-6)
        points=j.clip(mean[:,None],start+buf,start+gap-buf)
        idx=j.argmin(j.where(gap>0,j.abs(points-mean[:,None]),j.inf),1)
        point=points[j.arange(len(valid)),idx]
        y=j.where(((mode==2)|(mode==4))&known[:,3],point,y)
        y=j.where(mode==0,u[:,1]*1.5-.75,y)
        y=j.where((mode<=1)&known[:,3],value[:,3],y)
        g=j.where(mode==0,j.floor(u[:,0]*3).astype(int),g)
        gate=j.where(known[:,:3],value[:,:3],jax.nn.one_hot(g,3))
        return j.concatenate([gate,j.where(mass>0,y,j.nan)[:,None]],1)


def shuffle_triggers(bad,eligible,key):
    # Fixed blocks coincide with bootstrap clusters. Self-history quota, per axis.
    ranks=jax.random.uniform(key,(len(bad)//16,16,2))
    order=j.argsort(j.where(eligible.reshape(ranks.shape),ranks,2.),axis=1)
    take=j.argsort(order,axis=1)<bad.reshape(ranks.shape).sum(1,keepdims=True)
    return take.reshape(bad.shape)


class Repair(Roll):
    def init(self,n):
        x,z,l,last=super().init(n)
        return x,j.zeros((n,self.k,12)),l,last

    def act(self,p,state,q,rng,ep,mode):
        x,z,l,last=state
        noise,_=jax.random.split(rng)
        def draw(_):
            data=public(81,x,l,j.full((len(q),),ep),None)
            past,valid,_,mask=data
            proposal=self.est.apply(p['est'],data,1,noise)
            gate=proposal[:,:3].argmax(1)
            y=proposal[:,3]
            u=jax.random.uniform(noise,(len(q),2))
            ng,ny,total,allowed=infer(past,valid,u)
            excluded=(valid & (past[...,-1]==0) &
                      (j.hypot(past[...,-5]-1,past[...,-4]-y[:,None])<.115)).any(1)
            outside=j.abs(y)>.75
            eligible=~mask[:,[0,3]]
            bad=j.stack((~allowed[j.arange(len(q)),gate],excluded|outside),1)&eligible
            moves=bad & j.array([[0,0],[1,0],[0,1],[1,1],[0,0],[0,0]],bool)[mode]
            moves=j.where(mode==4,shuffle_triggers(bad,eligible,jax.random.fold_in(noise,477)),moves)
            moves=moves.at[:,1].set(j.where(mode==5,outside&eligible[:,1],moves[:,1]))
            newg=j.where(moves[:,0],ng,gate)
            newy=j.where(moves[:,1],ny,y)
            code=j.concatenate([jax.nn.one_hot(newg,3),newy[:,None]],1)
            ok=(total>0)&allowed.any(1)&j.isfinite(proposal).all(1)
            return j.concatenate([j.where(ok[:,None],code,j.nan),proposal,bad,moves],1)
        pair=jax.lax.cond(ep==last,lambda _:z[:,ep],draw,None)
        a=Controller(81).apply(p['actor'],features(81,q,pair[:,:4]))
        return a,pair


def run(s,i):
    guard(i)
    assert s in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    g=Game(81,s)
    actor=params(93,s,'Adapt')
    for sp in SPLITS:
        w=g.sets[sp]=route(ES,sp)
        with np.load(raw(144,42 if REPEAT else s,'Uniform',sp)) as f:
            assert set(map(bytes,w['world'])).isdisjoint(map(bytes,f['world']))
    for group in (('decision','direct') if i==146 else HEADS):
        par=dict(actor=actor,goal=0.,est=0.)
        if group=='decision':
            agent=Roll(g,Decision(),14)
            arms=DECISIONS
        elif group=='direct':
            agent=Agent('DPT',g.d,g.a,True,1500)
            arms=DIRECT
        else:
            agent=Repair(g,Partial(group,4,False),14)
            arms=REPAIRS
            par['est']=load_model(modeldir(137,s)/('Fit'+group+'.msgpack'),LEARN)
        runner=g.make_roll(agent,False)
        for mode,arm in enumerate(arms):
            m=arm+group if i==147 else arm
            if group=='direct':
                par=load_model(modeldir(81,s)/(m+'.msgpack'))
            for sid,sp in enumerate(SPLITS):
                guard(i)
                path=file(i,s,m,sp)
                if path.exists():
                    with np.load(path) as f:assert f['protocol']==digest(PLAN)
                    continue
                r,c,b,l,*trace=runner(par,sp,np.arange(256),20,0 if m in DIRECT else mode,ES+sid)
                more={}
                if trace:
                    pair,x=trace
                    assert np.isfinite(pair).all() and np.isfinite(x).all()
                    z=pair[:,:,:4] if i==147 else pair[:,:,4:]
                    xy=x[...,-5:-3]
                    stats=audit(xy,l,r,c,g.sets[sp]['world'],z,m)
                    more.update(executed=z,flags=stats,xy=xy,step_cost=x[...,-3],step_reward=x[...,-1],
                                actor_sha=digest(modeldir(93,s)/'Adapt.msgpack'))
                    if i==147:
                        bad=pair[:,:,8:10].astype(bool)
                        moves=pair[:,:,10:12].astype(bool)
                        assert not moves[stats[:,:,6]].any()
                        if arm=='Random':
                            for axis in (0,1):
                                np.testing.assert_array_equal(moves[:,:,axis].reshape(16,16,20).sum(1),
                                                              bad[:,:,axis].reshape(16,16,20).sum(1))
                        if arm=='Original':more['tokens']=x
                        if arm in ('Both','Gate'):assert not stats[:,:,2].any()
                        if arm in ('Both','Goal'):assert not stats[:,:,4][~stats[:,:,6]].any()
                        more.update(proposal=pair[:,:,4:8],bad=bad,moves=moves,
                                    est_sha=digest(modeldir(137,s)/('Fit'+group+'.msgpack')))
                else:
                    more.update(actor_sha=digest(modeldir(81,s)/(m+'.msgpack')))
                assert np.array_equal(r,b) and np.isin(c,[0,1]).all()
                write(path,method=m,seed=s,split=sp,eval_seed=ES,protocol=digest(PLAN),budget=np.zeros(g.n),
                      reward=r,cost=c,success=b,length=l,**more,**g.sets[sp])
                note(i,s,m,sp,'saved')


if __name__=='__main__':
    run(int(sys.argv[1]),int(sys.argv[2]))
