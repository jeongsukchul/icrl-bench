"""Inference-only. Diagnostics from completed transitions never enter policy inputs."""
import sys,time
import jax
import jax.numpy as j
import numpy as np
from prefix_run import Agent,load_model
from usage_spec import (PLAN,SEEDS,SPLITS,NEW,KINDS,modeldir,digest,guard,ref,raw,write,note)

class Select(Agent):
    def act(self,p,st,q,rng,ep,mode):
        mem,n,_,blank,_=st
        mask=j.arange(self.length)[None]<n[:,None]
        key,_=jax.random.split(rng)
        eps=jax.random.normal(key,blank.shape)
        z=self.est.apply(p['est'],mem[:,:,32:],mask,key,1,noise=eps)
        slot=j.clip(j.rint(10*q[:,5]).astype(j.int32),0,9)
        selected=(slot+(mode==1))%10
        target=z.reshape(-1,10,2)[j.arange(len(q)),selected]
        code=j.where(mode==2,z,j.tile(target[:,None,:],(1,1,10)))
        code=j.where(mode==3,j.zeros_like(code),code)
        action=self.policy.apply(p['policy'],mem[:,:,:32],mask,q,code)
        return action,(eps,z)

    def record_estimate(self,q,draw):
        # Store before seeing the resulting reward. Logged for scoring after the rollout only.
        slot=np.rint(q[:,5]*10).astype(int)
        goals=np.asarray(draw[1]).reshape(-1,10,2)
        self.traces.append((slot,goals[np.arange(len(q)),slot.clip(0,9)],
                            goals[np.arange(len(q)),(slot.clip(0,9)+1)%10]))

def reach(s):
    import reacher10 as old
    from control_checks import PLAN as trained
    g=old.Game10(s)
    actors={m:load_model(modeldir(114,s)/(m+'.msgpack'),trained) for m in ('TrainCurrent','TrainTruth')}
    for kind in KINDS:
        ag=Select(kind,20,2,True,900)
        roll=g.make_roll(ag,False)
        est=load_model(modeldir(113,s)/('Fit'+kind+'Full.msgpack'),old.SPEC)
        for mode,label in enumerate(['Current','Shift','All']+(['Zero'] if kind=='Point' else [])):
            m=label+kind if mode!=3 else 'Zero'
            p={**actors['TrainTruth' if mode==2 else 'TrainCurrent'],**est}
            assert set(p)=={"policy","polmem","est","estmem"}
            for sid,sp in enumerate(SPLITS):
                guard(117)
                path=raw(117,s,m,sp)
                if path.exists():continue
                start=time.monotonic()
                w=g.env[sp]
                original=ref(117,s,'DPTFull',sp)
                for a,b in [('world',w.task),('starts',w.starts)]:np.testing.assert_array_equal(original[a],b)
                w.progress[:]=-1
                ag.traces=[]
                r,_,y,l=roll(p,sp,np.arange(g.n),g.k,mode,old.ES+sid)
                assert np.array_equal(w.progress==10,y) and (w.progress>=0).all()
                slots,current,shift=[np.stack(v,axis=1) for v in zip(*ag.traces)]
                assert slots.shape==(g.n,g.k*g.h) and (slots[:,::g.h]==0).all()
                assert np.isfinite(r).all() and np.isfinite(current).all() and np.isfinite(shift).all()
                write(path,seed=s,method=m,eval_seed=old.ES,split=sp,protocol=digest(PLAN),reward=r,
                      success=y,length=l,progress=w.progress,world=w.task,starts=w.starts,slots=slots,
                      current=current,shift=shift,seconds=time.monotonic()-start)
                note(s,m,sp,'saved',round(time.monotonic()-start,2))

if __name__=='__main__':
    s,e=map(int,sys.argv[1:3])
    assert s in SEEDS and e in NEW
    guard(e)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    if e==117:reach(s)
    else:
        from usage_route import route
        route(s)
