"""Recreate only unedited common histories and direct replay controls on fresh maps."""
from matched_spec import *
from p0_route import Repair, Game, Partial, Agent, params, load_model, LEARN, route

def generate(s):
    assert E==152
    guard()
    g=Game(81,s)
    actor=params(93,s,'Adapt')
    for sp in SPLITS:
        a=g.sets[sp]=route(ES,sp)
        for old in (2026123147,2026123130,2026123001,2026123011,2026123021):
            assert set(map(bytes,a['world'])).isdisjoint(map(bytes,route(old,sp)['world']))
        assert set(map(bytes,a['world'])).isdisjoint(map(bytes,np.array(g.sets['train']['world'],dtype='f')))
    for h in (*HEADS,'direct'):
        direct=h=='direct'
        agent=Agent('DPT',g.d,g.a,True,1500) if direct else Repair(g,Partial(h,4,False),14)
        runner=g.make_roll(agent,False)
        for m in (DIRECT if direct else ('Original'+h,)):
            if direct:
                file=modeldir(81,s)/(m+'.msgpack')
                par=load_model(file)
            else:
                file=modeldir(137,s)/('Fit'+h+'.msgpack')
                par=dict(actor=actor,goal=0.,est=load_model(file,LEARN))
            for sid,sp in enumerate(SPLITS):
                guard()
                path=raw(E,s,m,sp)
                sha=path.with_suffix('.sha')
                if sha.exists():
                    assert sha.read_text()==digest(path)
                    continue
                r,c,b,l,*trace=runner(par,sp,np.arange(256),20,0,ES+sid)
                extra={}
                if not direct:
                    pair,x=trace
                    assert np.isfinite(pair).all() and np.isfinite(x).all() and not pair[...,10:].any()
                    extra=dict(executed=pair[:,:,:4],tokens=x,actor_sha=digest(modeldir(93,s)/'Adapt.msgpack'))
                assert np.array_equal(r,b) and np.isin(c,[0,1]).all()
                write(path,method=m,seed=s,split=sp,eval_seed=ES,protocol=digest(PLAN),budget=np.zeros(256),
                      reward=r,cost=c,length=l,weight_sha=digest(file),**extra,**g.sets[sp])
                sha.write_text(digest(path))
            note(E,s,m,'source saved')
