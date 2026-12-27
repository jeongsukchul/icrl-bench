"""Fresh paired DarkPoint evaluation. Use 3 x 256 in every arm including direct policies."""
import sys
import jax
import jax.numpy as j
from rank_spec import *
from rank_agent import Ranked
from count_dark_data import static
from count_validity import violations
from prefix_run import load_model
from control_run import Game, params
from prefix_model import Agent
from partial_agent import Partial
from partial_spec import PLAN as EST

def setup():
    g=Game(80,42)
    seen=set()
    for part in g.sets.values():seen.update(map(bytes,np.asarray(part['world'],'f')))
    for sid,sp in enumerate(SPLITS):
        seen.update(map(bytes,previous(42,'DPTFull',0,sp)['world']))
        seen.update(map(bytes,np.asarray(g.dp.scenarios(2026123131,11+sid,256,sp)[0],'f')))
    for sid,sp in enumerate(SPLITS):
        w,b,k=map(np.asarray,g.dp.scenarios(ES,11+sid,256,sp))
        assert len(set(map(bytes,w)))==256 and seen.isdisjoint(map(bytes,w))
        assert not violations(w.reshape(256,18)/1.5)[0].any()
        g.sets[sp]=dict(world=w,budget=b,keys=k)
        seen.update(map(bytes,w))
    return g

def bank_for(g,s):
    d=read(modeldir(131,s)/'attempts.npz')
    assert d['protocol']==digest(out(131)/'registered.md') and len(set(d['index']))==384
    a=d['target'].astype('f')
    np.testing.assert_allclose(a,g.target()[d['index']],atol=1e-6)
    bank=a[np.arange(len(a))%128<112]
    assert bank.shape==(336,18)
    return bank

def unpack(tr,tok,i,n):
    b=slice(256*i,256*(i+1))
    y,idx,proposals,z,v=np.split(tr[b],[18,24,24+n*18,24+n*36],axis=-1)
    idx=idx.reshape(256,20,3,2).astype('i')
    z,proposals=[a.reshape(256,20,n,18) for a in (z,proposals)]
    v=v.reshape(256,20,n,3,2)
    np.testing.assert_array_equal(v[...,0,:],v[...,2,:])
    picked,ix,_=choices(z,v,True)
    np.testing.assert_array_equal(idx,ix)
    np.testing.assert_array_equal(y,picked[:,:,i])
    assert not violations(z)[0].any() and not violations(picked)[0].any()
    return dict(selected=y,draws=z,unconstrained=proposals,scores=v,indices=idx,
                events=tok[b][...,[12,13,-5,-4,-1,-3]])

def evaluate(worker):
    guard()
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    g=setup()
    for m,n in WORK[worker]:
        is_static=m in ('Uniform','TrainPrior')
        if n:
            est=None if is_static else Partial(m,18,False)
            agent=Ranked(g,est,n)
            cells=[(m,n,'Valid',rule) for rule in RULES]
        else:
            agent=Agent('DPT',g.d,g.a,True,1500)
            cells=[(m,0,'','')]
        run=g.make_roll(agent,False)
        for s in SEEDS:
            if n:
                theta=dict(seed=s,actor=params(92,s,'Adapt'),rules=j.arange(3),
                           net=load_model(modeldir(159,s)/'FitEvidence.msgpack',out(159)/'registered.md'))
                if not is_static:theta['est']=load_model(modeldir(138,s)/('Fit'+m+'.msgpack'),EST)
            else:theta=load_model(modeldir(80,s)/(m+'.msgpack'))
            for sid,sp in enumerate(SPLITS):
                guard()
                files=[path(s,cell,sp) for cell in cells]
                if all(f.with_suffix('.sha').exists() for f in files):
                    for f in files:assert read(f)['protocol']==digest(PLAN)
                    continue
                note('begin',s,m,n,sp)
                if is_static:
                    theta['draws']=np.ascontiguousarray(static(bank_for(g,s),s,sid,eval_seed=ES)[m][:,:,:n])
                    assert not violations(theta['draws'])[0].any()
                r,c,h,l,*extra=run(theta,sp,np.tile(np.arange(256),3),20,1 if n else 0,ES+sid)
                assert np.array_equal(r,h) and r.shape==(768,20)
                assert (c>=0).all() and (c<=5*l).all() and (l>0).all() and (l<=75).all()
                if n:
                    tr,tok=extra
                    assert np.isfinite(tr).all() and np.isfinite(tok).all()
                    np.testing.assert_array_equal(tok[...,-1].sum(2),r)
                    np.testing.assert_array_equal(tok[...,-3].sum(2),c)
                else:
                    for val in (r,c,l):
                        np.testing.assert_array_equal(val,np.tile(val[:256],(3,1)))
                scene=dict(g.sets[sp])
                scene['budget']=np.broadcast_to(scene['budget'][:,None],(256,20))
                for i,(cell,f) in enumerate(zip(cells,files)):
                    b=slice(256*i,256*(i+1))
                    fields=unpack(tr,tok,i,n) if n else {}
                    if is_static:np.testing.assert_array_equal(fields['unconstrained'],theta['draws'])
                    if f.with_suffix('.sha').exists():
                        old=read(f)
                        for k,a in dict(reward=r[b],cost=c[b],length=l[b],**fields).items():np.testing.assert_array_equal(old[k],a)
                        continue
                    save(f,**fields,**scene,reward=r[b],cost=c[b],length=l[b],seed=s,split=sp,eval_seed=ES,
                         method=label(*cell),count=n,protocol=digest(PLAN))
                    note('saved',f.name)
if __name__=='__main__':evaluate(int(sys.argv[1]))
