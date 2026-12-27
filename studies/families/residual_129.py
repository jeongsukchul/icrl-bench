"""E129. Intervention is applied to the goal subvector only, after first success."""
import sys,time
import numpy as np, jax, jax.numpy as j
from residual_spec import *
from prefix_model import Agent,Estimator,encode,append
from control_run import Controller,features,params,Game,load_model
import reward_fit as baseline
from reward_transfer import route
TEST=2026123129
class Retain:
    def __init__(self,g,kind):
        self.e=g.e
        self.d=g.d
        self.est=Estimator('Point',g.d) if kind=='Point' else baseline.net(g.e,kind)
    def init(self,n):
        return (j.zeros((n,1500,32)),j.zeros(n,j.int32),j.int32(-1),j.zeros((n,self.d)),
                j.zeros(n,bool),j.zeros((n,2)))
    def act(self,p,state,q,rng,ep,mode):
        mem,num,last,saved,found,xy=state
        def sample(_):
            key,_=jax.random.split(rng)
            noise=jax.random.normal(key,(len(q),1,self.d))
            z=self.est.apply(p['est'],mem,j.arange(1500)[None]<num[:,None],key,1,noise=noise)[:,0]
            goal=j.where(mode==2,-xy,xy)
            use=found&(mode!=0)
            if self.e==81:
                gate=jax.nn.one_hot(z[:,:3].argmax(1),3)
                return j.concatenate([gate,j.where(use,goal[:,1],z[:,3])[:,None]],1)
            return z.at[:,:2].set(j.where(use[:,None],goal,z[:,:2]))
        code=jax.lax.cond(ep==last,lambda _:saved,sample,None)
        return Controller(self.e).apply(p['actor'],features(self.e,q,code)),code
    def update(self,p,state,ep,x,valid,success,code):
        mem,num,_,_,found,xy=state
        hit=valid&(x[:,-1]==1)
        mem,num=append((mem,num),encode(p['estmem'],x),valid)
        return mem,num,ep,code,found|hit,j.where((hit&~found)[:,None],x[:,-5:-3],xy)

def run(e,s,heads=('direct','Point',*HEADS)):
    check(129)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    g=Game(e,s)
    for i,sp in enumerate(SPLITS):
        if e==81:g.sets[sp]=route(TEST,sp)
        else:
            w,b,k=map(np.asarray,g.dp.scenarios(TEST,11+i,g.n,sp))
            g.sets[sp]=dict(world=w,budget=b,keys=k)
    ids=lambda sp:set(map(bytes,np.asarray(g.sets[sp]['world'],'f')))
    assert ids('ID').isdisjoint(ids('OOD')) and (ids('ID')|ids('OOD')).isdisjoint(ids('train'))
    actor=params(e+12,s,'Adapt')
    for head in heads:
        if head=='direct':
            agent=Agent('DPT',g.d,g.a,True,1500)
            arms=[(m,0,load_model(modeldir(e,s)/(m+'.msgpack'))) for m in SOURCES]
        else:
            agent=Retain(g,head)
            weights=load_model(modeldir(e,s)/'FitPointFull.msgpack') if head=='Point' else baseline.model(e,s,head)
            arms=[(m+head,i,dict(weights,actor=actor)) for i,m in enumerate(('Base','First','Sham'))]
        roll=g.make_roll(agent,False)
        for m,i,p in arms:
            for sid,sp in enumerate(SPLITS):
                check(129)
                path=dest(129,e,s,m,sp)
                if path.exists():continue
                scene=g.sets[sp]
                start=time.monotonic()
                r,c,y,l=roll(p,sp,np.arange(g.n),g.k,i,TEST+sid)
                assert np.isfinite(r+c).all() and np.array_equal(r,y)
                write(path,method=m,seed=s,task=e,eval_seed=TEST,protocol=digest(PLAN),split=sp,
                      reward=r,cost=c,success=y,length=l,**dict({'budget':np.zeros(g.n)},**scene))
                note(e,s,m,sp,r.sum(1).mean(),c.mean(),round(time.monotonic()-start,2))
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1])%100)
