"""Paired CRAX rollouts. Only public history is supplied to the policy and scorer."""
import sys
import jax
import jax.numpy as j
from valid_spec import *
from valid_agent import ScoreAgent
from count_validity import violations
from prefix_run import load_model
from control_run import Game,params
from partial_agent import Partial
from partial_spec import PLAN as EST

def evaluate(block):
    guard()
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    m,n=BLOCKS[block]
    g=Game(80,42)
    for sp in SPLITS:
        a=previous(42,'DPTFull',0,sp)
        g.sets[sp]=dict(world=a['world'],budget=a['budget'][:,0],keys=a['keys'])
    run=g.make_roll(ScoreAgent(g,Partial(m,18,False),n),False)
    for s in SEEDS:
        theta=dict(seed=s,actor=params(92,s,'Adapt'),rules=j.arange(3),
                   net=load_model(modeldir(159,s)/'FitEvidence.msgpack',out(159)/'registered.md'),
                   est=load_model(modeldir(138,s)/('Fit'+m+'.msgpack'),EST))
        for sid,sp in enumerate(SPLITS):
            old=previous(s,m,n,sp)
            scene={k:old[k] for k in ('world','budget','keys')}
            for key,val in g.sets[sp].items():
                np.testing.assert_array_equal(scene[key][:,0] if key=='budget' else scene[key],val)
            for mode,support in enumerate(SUPPORT):
                guard()
                files=[path(s,(m,n,support,r),sp) for r in RULES]
                if all(f.with_suffix('.sha').exists() for f in files):
                    for f in files:assert read(f)['protocol']==digest(PLAN)
                    continue
                note('begin',s,m,n,sp,support)
                r,c,h,l,tr,tok=run(theta,sp,np.tile(np.arange(256),3),20,mode,ES+sid)
                assert np.array_equal(r,h) and (c>=0).all() and (c<=5*l).all()
                assert (l>0).all() and (l<=75).all() and np.isfinite(tr).all() and np.isfinite(tok).all()
                np.testing.assert_array_equal(tok[...,-1].sum(2),r)
                np.testing.assert_array_equal(tok[...,-3].sum(2),c)
                for i,f in enumerate(files):
                    b=slice(256*i,256*(i+1))
                    y,idx,proposals,z,v=np.split(tr[b],[18,24,24+n*18,24+n*36],axis=-1)
                    idx=idx.reshape(256,20,3,2).astype('i')
                    z,proposals=[a.reshape(256,20,n,18) for a in (z,proposals)]
                    v=v.reshape(256,20,n,3,2)
                    picked,ix,_=choices(z,v,mode==1)
                    np.testing.assert_array_equal(idx,ix)
                    np.testing.assert_array_equal(y,picked[:,:,i])
                    if mode:assert not violations(z)[0].any() and not violations(picked)[0].any()
                    else:np.testing.assert_array_equal(z,proposals)
                    np.testing.assert_allclose(proposals[:,0],old['draws'][:,0],rtol=0,atol=2e-5)
                    if f.with_suffix('.sha').exists():
                        np.testing.assert_array_equal(read(f)['selected'],y)
                        continue
                    fields=dict(selected=y,draws=z,scores=v,indices=idx,events=tok[b][...,[12,13,-5,-4,-1,-3]])
                    if mode:fields['unconstrained']=proposals
                    save(f,**fields,**scene,reward=r[b],cost=c[b],length=l[b],seed=s,split=sp,eval_seed=ES,
                         method=label(m,n,support,RULES[i]),count=n,protocol=digest(PLAN))
                    note('saved',f.name,float(r[b].sum(1).mean()),float(c[b].mean()))

if __name__=='__main__':evaluate(int(sys.argv[1]))
