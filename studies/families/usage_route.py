"""Closed-loop E116. Donor samples use a *fixed* reference rollout per estimator and projection."""
import time
import numpy as np
import jax
import jax.numpy as j
from control_run import Deploy,Controller,features,params,Game,load_model
from usage_spec import guard,ref,raw,modeldir,digest,PLAN,write,note,SPLITS

class Route(Deploy):
    route_trace=True
    def init(self,n):
        mem,num,last,_=super().init(n)
        return mem,num,last,j.zeros((n,8))
    def act(self,p,state,q,rng,ep,mode):
        mem,num,last,saved=state
        def sample(_):
            noise,_=jax.random.split(rng)
            eps=jax.random.normal(noise,(len(q),1,4))
            def infer(shift):
                mask=j.arange(self.length)[None]<j.roll(num,shift)[:,None]
                return self.base.est.apply(p['est'],j.roll(mem,shift,axis=0),mask,noise,1,noise=eps)[:,0]
            z=infer(0)
            donor=infer(1)
            # Raw or projected donor is fixed before starting a Swap or Both trajectory.
            z=j.where((mode==2)|(mode==3),p['swap'][:,ep],z)
            gate=j.argmax(z[:,:3],axis=1)
            uniform=jax.random.randint(jax.random.fold_in(noise,51),gate.shape,0,3)
            valid=jax.nn.one_hot(j.where(mode==4,uniform,gate),3)
            z=z.at[:,:3].set(j.where((mode==1)|(mode==3)|(mode==4),valid,z[:,:3]))
            return j.concatenate((z,donor),axis=1)
        codes=jax.lax.cond(last==ep,lambda _:saved,sample,None)
        a=Controller(self.e).apply(p['actor'],features(self.e,q,codes[:,:4]))
        return a,codes

def route(s):
    g=Game(81,s)
    n=g.n
    assert n==256
    actor=params(93,s,'Adapt')
    for kind in ('FM','Gaussian'):
        ag=Route(g,kind)
        runner=g.make_roll(ag,False)
        p={**load_model(modeldir(81,s)/('Fit'+kind+'Full.msgpack')),'actor':actor}
        assert set(p)=={"actor","est","estmem"}
        for sid,sp in enumerate(SPLITS):
            original=ref(116,s,'Adapt'+kind,sp)
            world,starts=[g.sets[sp][k] for k in ('world','starts')]
            for k in ('world','starts'):np.testing.assert_array_equal(g.sets[sp][k],original[k])
            assert (world!=np.roll(world,1,axis=0)).any(1).all()
            for mode,m in enumerate(['Raw'+kind,'Project'+kind,'Swap'+kind,'Both'+kind]+(['RandomGate'] if kind=='FM' else [])):
                guard(116)
                path=raw(116,s,m,sp)
                if path.exists():continue
                start=time.monotonic()
                swap=np.zeros((n,g.k,4),'f')
                if mode in (2,3):
                    with np.load(raw(116,s,('Raw' if mode==2 else 'Project')+kind,sp)) as d:
                        swap=d['donor']
                r,c,y,l,proposals,xy,passed=runner({**p,'swap':j.asarray(swap)},sp,np.arange(n),g.k,mode,g.es+sid)
                z,donor=np.split(proposals,2,axis=2)
                assert np.isfinite(proposals).all() and np.isfinite(xy).all()
                assert np.all(r+c<=1) and np.array_equal(r,y) and (passed>=r).all()
                if mode==0:np.testing.assert_allclose(z[:,0],donor[:,0],atol=1e-5)
                distance=np.linalg.norm(xy-np.stack([np.ones(n),world[:,1]],-1)[:,None],axis=-1)
                write(path,seed=s,method=m,eval_seed=g.es,split=sp,protocol=digest(PLAN),reward=r,
                      success=y,length=l,cost=c,budget=np.zeros(n),world=world,starts=starts,
                      z=z,donor=donor,passed=passed,final_xy=xy,distance=distance,seconds=time.monotonic()-start)
                note(s,m,sp,'saved',round(time.monotonic()-start,2))
