"""Registered interventions on E113 and E89."""
from prefix_spec import *
from pathlib import Path
import numpy as np
import json,sys,time
PLAN=REPO/'research/protocols/20261220_context_control.md'
EXTRA=PLAN.with_name('20261220_context_checks.md')
REACH=('TruthFM','ShuffleFM','TruthGaussian','ShuffleGaussian','TruthPoint','ShufflePoint','TrainTruth','TrainCurrent','Expert')
PUSH=('ExpertApproach','ExpertPush','ExpertLower','Replay','Relative','Balanced','Hierarchy')
def validate(e):
    assert digest(PLAN)==digest(out(e)/'registered.md') and digest(EXTRA)==digest(out(e)/'extra.md')
    for d in (ROOT,ROOT.parent,REPO,ROOT.parent/'transfer_interventions_1217'):
        if any((d/f).exists() for f in ('PAUSE','STOP')):raise SystemExit(8)
def original(e,s,m,sp):
    p=raw(e,s,m,sp)
    assert digest(p)==json.loads((out(e)/'check.json').read_text())['sha256'][p.name]
    with np.load(p) as r:return dict(r)
def reach(s,job):
    import reacher10 as prev
    from prefix_run import Agent,load_model,train,archive,jax,j
    from prefix_physics import reach as simulate
    g=prev.Game10(s)
    folder=modeldir(114,s)
    folder.mkdir(parents=True,exist_ok=True)
    n=g.n
    class Known(Agent):
        def training_codes(self,q,z):
            if job=='TrainCurrent':
                slot=j.clip(j.rint(q[:,5]*10).astype(j.int32),0,9)
                z=j.tile(z.reshape(-1,10,2)[j.arange(len(q)),slot],(1,10))
            return z[:,None]
        def act(self,p,st,q,rng,ep,mode):
            z=self.training_codes(q,p['truth'])
            mask=j.arange(self.length)[None]<st[1][:,None]
            a=self.policy.apply(p['policy'],st[0],mask,q,z)
            return a,(st[3],st[4])
    ag=Known('DPT',20,2,True,900)
    if job=='Expert':modes=['Expert']
    elif job.startswith('Train'):
        data=jax.device_put(archive(g))
        g.e=114
        g.protocol=PLAN
        g.check=lambda:validate(114)
        params=train(g,ag,'',data,job,{})
        modes=[job]
    else:
        old=job+('1' if job!='Point' else '')+'Full'
        params=load_model(modeldir(113,s)/(old+'.msgpack'),prev.SPEC)
        modes=['Truth'+job,'Shuffle'+job]
    for m in modes:
        for sid,sp in enumerate(SPLITS):
            validate(114)
            start=time.monotonic()
            w=g.env[sp]
            original_data=original(113,s,'FM1Full',sp)
            np.testing.assert_array_equal(original_data['world'],w.task)
            np.testing.assert_array_equal(original_data['starts'],w.starts)
            ix=np.arange(n)
            w.progress[:]=-1
            if job=='Expert':
                r=np.zeros((n,3))
                for ep in range(3):
                    stream=simulate(w,ix,ep,g.h)
                    for t in range(g.h):
                        q,u=next(stream)
                        r[:,ep]+=stream.send(u)[0]
                    stream.close()
                y=w.progress==10
                l=np.full(y.shape,g.h)
            else:
                z=w.task.reshape(n,20)/.195
                if m.startswith('Shuffle'):z=np.roll(z,1,axis=0)
                r,_,y,l=g.make_roll(ag,False)({**params,'truth':j.asarray(z)},sp,ix,3,0,prev.ES+sid)
            assert (w.progress>=0).all() and np.array_equal(y,w.progress==10)
            for seed in (SEEDS if job=='Expert' else [s]):
                write(raw(114,seed,m,sp),seed=seed,method=m,split=sp,eval_seed=prev.ES,protocol=digest(PLAN),
                      reward=r,success=y,length=l,progress=w.progress,world=w.task,starts=w.starts,
                      seconds=time.monotonic()-start,shared_reference=job=='Expert')
            note(s,m,sp,r.sum(1).mean(),w.progress.mean(),y.mean())
if __name__=='__main__':
    import jax
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    seed=int(sys.argv[1])%100
    job=sys.argv[2]
    assert seed in SEEDS
    if job in PUSH:
        validate(115)
        from push_intervene import run
        run(seed,job)
    else:
        validate(114)
        reach(seed,job)
