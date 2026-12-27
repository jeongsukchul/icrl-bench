"""Use the idle fourth device for pending late cells of the same registered runs."""
import sys
import numpy as np
from count_spec import DARK,SEEDS,ID,EVAL,SPLITS,PLAN,guard,modeldir,file,save,digest,note,read
from count_run import Game,load_model,Agent,params,Partial,EST
from count_dark import Dark,extract
from count_spec import check_choice
import jax

assert DARK and len(jax.devices())==1 and jax.default_backend()=='gpu'
guard()
# Direct and FM in reverse order. The forward workers verify and skip signed files.
g=Game(80,42)
for sid,sp in enumerate(SPLITS):
    w,b,k=map(np.asarray,g.dp.scenarios(EVAL,11+sid,256,sp))
    g.sets[sp]=dict(world=w,budget=b,keys=k)
direct=g.make_roll(Agent('DPT',g.d,g.a,True,1500),False)
flow=g.make_roll(Dark(g,Partial('FM',18,False),34),False)
for m,n in [('ASTEROIDFull',0),('DPTFull',0)]+[('FM',n) for n in (64,32,16,8,4,2,1)]:
    for s in SEEDS:
        if n:
            theta=dict(actor=params(92,s,'Adapt'),net=load_model(modeldir(ID,s)/'FitEvidence.msgpack',PLAN),
                       seed=s,est=load_model(modeldir(138,s)/'FitFM.msgpack',EST))
        else:theta=load_model(modeldir(80,s)/(m+'.msgpack'))
        for sid,sp in enumerate(SPLITS):
            guard()
            if file(s,'GMM4',16,'ID').with_suffix('.sha').exists():
                note('forward worker approaching',s)
                break
            dest=file(s,m,n,sp)
            if dest.with_suffix('.sha').exists():
                assert read(dest)['protocol']==digest(PLAN)
                continue
            r,c,hit,l,*data=(flow if n else direct)(theta,sp,np.arange(256),20,n,EVAL+sid)
            assert np.array_equal(r,hit) and (c>=0).all() and (c<=5*l).all()
            assert r.shape==(256,20) and (l>0).all() and (l<=75).all()
            extra={}
            if n:
                pair,tok=data
                assert np.isfinite(pair).all() and np.isfinite(tok).all()
                np.testing.assert_array_equal(tok[...,-1].sum(2),r)
                np.testing.assert_array_equal(tok[...,-3].sum(2),c)
                extra=extract(pair,n)
                check_choice(extra['draws'],extra['errors'],extra['selected'],n)
            scene=dict(g.sets[sp])
            scene['budget']=np.broadcast_to(scene['budget'][:,None],r.shape)
            assert not dest.exists()
            save(dest,reward=r,cost=c,length=l,seed=s,method=m,count=n,split=sp,
                 eval_seed=EVAL,protocol=digest(PLAN),**extra,**scene)
            note(ID,s,m,n,sp,'saved')
