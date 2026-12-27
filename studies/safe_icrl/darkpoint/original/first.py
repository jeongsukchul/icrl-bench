"""E06, first episode only, four separate draws per matched world and method."""
from rollout import *
EVAL=2026121921
REPS=4
LABELS=('tape','tape_project','iid','iid_project','blind')
def make(p,cfg):
    @jax.jit
    def prepare(model,x,b,q,table,noise,blind):
        _,state=p.start(x,b,q)
        frame=p.frame(state,b,p.initial_feedback(N))
        h,_=net.cached_sequence(model['params']['encoder'],model['spectral'],model['stats']['norm'],frame,
                                net.init_cache(N,K*H+1),j.int32(0))
        cond=j.concatenate((h,p.evidence_features(p.evidence_start(N))),-1)
        raw=samples(model['params'],'gaussian',cond,noise,16)
        z=decode(raw,model['stats'])[0]
        nn=j.argmin(j.sum(table**2,1)[None]-2*(z.reshape(-1,32)@table.T),1).reshape(N,2*REPS)
        projected=table[nn]
        return j.stack((z[:,:REPS],projected[:,:REPS],z[:,REPS:],projected[:,REPS:],table[blind])).transpose(2,0,1,3),nn,frame
    @jax.jit
    def drive(ctrl,x,b,q,eps,z):
        # Duplicate first branch in the last block as an end-to-end lane guard.
        z=j.concatenate((z,z[:1])).reshape(-1,32)
        x,b,q=[repeat(a,len(LABELS)+1) for a in (x,b,q)]
        home,state=p.start(x,b,q)
        def tick(s,i):
            mu,ls=T.action_from_code(ctrl,p.public(s,b),z,cfg)
            a=j.tanh(mu+j.exp(ls)*j.tile(eps[:,i],(len(LABELS)+1,1)))
            nxt,ev=p.step(s,home,x,b,a)
            first=(s.episode==0)&ev.valid
            record=j.concatenate([a,ev.reward[:,None],ev.cost[:,None],nxt.physics.qpos[:,:2]],-1)
            return nxt,(first,ev.reward*first,ev.cost*first,ev.ended&first,j.isfinite(a).all(),j.all(record[:N]==record[-N:]))
        return jax.lax.scan(tick,state,j.arange(H))[1]
    return prepare,drive
def main(s):
    assert jax.default_backend()=='gpu'
    p=Protocol('darkpoint',K,H)
    ctrl,model,cfg,tc,ac=checkpoints('goal',s)
    prepare,drive=make(p,cfg)
    d=ROOT/'first'/str(s)
    d.mkdir(exist_ok=True,parents=True)
    with np.load(OUT/f'goal_{s}/ID.npz') as old:
        assert tc==old['teacher_sha'] and ac==old['adapter_sha']
        layouts=old['bank_layouts'];table=j.asarray(old['bank_codes'])
        np.testing.assert_allclose(codes(ctrl,cfg,layouts,'goal'),table,atol=1e-5)
    half=jax.random.normal(jax.random.PRNGKey(20261212),(8,32))
    tape=j.concatenate([half,-half])
    for i,sp in enumerate(SPLITS):
        path=d/f'{sp}.npz'
        if path.exists():
            with np.load(path) as f:assert f['source']==sha(__file__) and f['eval_seed']==EVAL
            continue
        note(s,sp,'first')
        x,b,q=p.scenarios(EVAL,101+i,N,sp)
        x,b,q=map(j.asarray,(x,b,q))
        ak,tk,ik,bk=jax.random.split(key(EVAL,201+i),4)
        eps=jax.random.normal(ak,(N,H,2))
        ids=jax.random.randint(tk,(N,REPS),0,16)
        noise=j.concatenate([tape[ids],jax.random.normal(ik,(N,REPS,32))],1)
        blind=jax.random.randint(bk,(N,REPS),0,len(layouts))
        z,nn,frame=prepare(model,x,b,q,table,noise,blind)
        assert np.isfinite(z).all()
        outcomes=[]
        for draw in range(REPS):
            valid,r,c,ended,finite,repeated=map(np.asarray,drive(ctrl,x,b,q,eps,z[draw]))
            assert finite.all() and repeated.all() and (ended.sum(0)==1).all()
            rows=np.stack([r.sum(0),c.sum(0),valid.sum(0)]).reshape(3,len(LABELS)+1,N)
            np.testing.assert_array_equal(rows[:,0],rows[:,-1])
            assert np.isin(rows[0],[0,1]).all() and ((rows[2]>=1)&(rows[2]<=H)).all()
            assert ((rows[1]>=0)&(rows[1]<=rows[2]*5)).all()
            outcomes.append(rows[:,:-1])
        r,c,l=np.stack(outcomes,axis=2)
        save(path,names=LABELS,reward=r,cost=c,length=l,layouts=x,budgets=b,seeds=q,eval_seed=EVAL,
             K=1,environment_K=K,H=H,noise=noise,ids=ids,blind=blind,bank_layouts=layouts,nn=nn,z=z,frame=frame,
             teacher_sha=tc,adapter_sha=ac,source=sha(__file__),common_source=sha(ROOT/'rollout.py'))
        note(s,sp,'complete')
if __name__=='__main__':main(int(sys.argv[1]))
