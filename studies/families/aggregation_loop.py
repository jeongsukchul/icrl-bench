"""Twenty real consecutive episodes, each method carries its own public history."""
import sys
from aggregation_model import *
from control_run import Controller,features,Game,params
from prefix_model import Agent
from partial_agent import Partial,public
from partial_spec import PLAN as EST
from transfer_outcome_agent import Attempts
from reward_transfer import route

class Correct(Attempts):
    def init(self,n):
        x,_,l,last=super().init(n)
        return x,j.zeros((n,20,12)),l,last

    def act(self,p,state,q,rng,ep,mode):
        x,z,l,last=state
        def propose(_):
            # Free ignores v and mask, Write uses only publicly confirmed values.
            data=public(81,x,l,j.full((len(x),),ep),None)
            noise,_=jax.random.split(rng)
            raw=self.est.apply(p['est'],data,j.where(mode==4,1,0),noise)
            cand=j.stack([raw[:,:3].argmax(1),raw[:,3]],1)
            def correct(_):
                draws=p['draws'][:,ep]
                risks=score(p['net'],p['pool'],x,l,j.concatenate([draws,cand[:,None]],1))
                risks=risks[:,:,:,(mode-1)%4]
                prior=risks[:,:32]
                ok=prior<=0
                fallback=~ok.any(1)
                idx=j.where(fallback,prior.argmin(1),ok.argmax(1))
                rep=j.take_along_axis(draws,idx[:,None],axis=1)[:,0]
                mask=(risks[:,32]>0)|(mode>=5)
                change=mask&(rep!=cand)
                return j.concatenate([j.where(mask,rep,cand),cand,change,fallback,mask,rep],1)
            return jax.lax.cond((mode==0)|(mode==4),lambda _:j.concatenate([cand,cand,j.zeros((len(x),8))],1),correct,None)
        pair=jax.lax.cond(ep==last,lambda _:z[:,ep],propose,None)
        code=j.concatenate([jax.nn.one_hot(pair[:,0].astype(int),3),pair[:,1:2]],axis=1)
        return Controller(81).apply(p['actor'],features(81,q,code)),pair

def run(s):
    assert s in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    guard(155)
    g=Game(81,s)
    net,codes,_,_=get_data(s)
    pool=load_model(modeldir(154,s)/'FitPool.msgpack',PLAN)
    actor=params(93,s,'Adapt')
    bank=codes[np.arange(len(codes))%128<112]
    draws={}
    for sid,sp in enumerate(SPLITS):
        w=g.sets[sp]=route(ES[155],sp)
        for prev in (2026123147,2026123152):
            assert set(map(bytes,w['world'])).isdisjoint(map(bytes,route(prev,sp)['world']))
        assert set(map(bytes,w['world'])).isdisjoint(map(bytes,np.asarray(g.sets['train']['world'],'f')))
        draws[sp]=bank[np.random.default_rng([2026124155,s,sid]).integers(len(bank),size=(256,20,32))]
    for h in (*HEADS,'direct'):
        direct=h=='direct'
        agent=Agent('DPT',g.d,g.a,True,1500) if direct else Correct(g,Partial(h,4,False),14)
        runner=g.make_roll(agent,False)
        names=DIRECT if direct else [*(m+h for m in RUN),*(ALL if h=='Point' else ())]
        if not direct:est=load_model(modeldir(137,s)/('Fit'+h+'.msgpack'),EST)
        for mode,m in enumerate(names):
            for sid,sp in enumerate(SPLITS):
                guard(155)
                file=raw(155,s,m,sp)
                if file.with_suffix('.sha').exists():
                    assert read(file)['protocol']==digest(PLAN)
                    continue
                p=load_model(modeldir(81,s)/(m+'.msgpack')) if direct else dict(
                    actor=actor,est=est,net=net,pool=pool,draws=draws[sp])
                r,c,b,l,*trace=runner(p,sp,np.arange(256),20,0 if direct else mode,ES[155]+sid)
                assert np.array_equal(r,b) and np.isin(c,[0,1]).all()
                assert r.shape==(256,20) and (l>0).all() and (l<=75).all()
                extra={}
                if trace:
                    pair,tokens=trace
                    assert np.isfinite(pair).all() and np.isfinite(tokens).all()
                    np.testing.assert_array_equal(tokens[..., -1].sum(2),r)
                    np.testing.assert_array_equal(tokens[..., -3].sum(2),c)
                    if mode not in (0,4):
                        flag=pair[:,:,8:10].astype(bool)
                        np.testing.assert_array_equal(pair[:,:,:2],np.where(flag,pair[:,:,10:],pair[:,:,2:4]))
                        assert flag.all() if mode>=5 else not flag[:,0].any()
                    extra=dict(pair=pair)
                save(file,reward=r,cost=c,length=l,budget=np.zeros_like(r),seed=s,method=m,split=sp,
                     eval_seed=ES[155],protocol=digest(PLAN),**g.sets[sp],**extra)
            note(155,s,m,'saved')
    for sp in SPLITS:
        rows=[read(raw(155,s,m,sp)) for m in methods(155)]
        cols=('reward','cost','length','budget')
        arrays={k:np.stack([r[k] for r in rows]) for k in cols}
        arrays['pair']=np.stack([r.get('pair',np.zeros((256,20,12),'f')) for r in rows])
        for h in HEADS:
            ids=[methods(155).index(m+h) for m in RUN]
            for k in cols:
                v=arrays[k][ids,:,0]
                np.testing.assert_array_equal(v,np.broadcast_to(v[0],v.shape))
        save(raw(155,s,'Loop',sp),**arrays,**g.sets[sp],seed=s,split=sp,names=methods(155),protocol=digest(PLAN))
    note(155,s,'verified')
if __name__=='__main__':run(int(sys.argv[1]))
