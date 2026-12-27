"""Online estimator + fixed-controller counterfactual replays on the CRAX release."""
from spec import *
import sys
import jax
import jax.numpy as j
from icrl_bench.artifacts import restored,sha
from icrl_bench.context import native_latent_teacher as T
from icrl_bench.context.estimators.native_direct_z import samples,decode
from icrl_bench.learners.scared import model as net
from icrl_bench.pipelines.crax_posterior import Protocol,key
from icrl_bench.envs.crax.scenarios import point_layouts
jax.config.update('jax_default_matmul_precision','highest')
net.configure_paper_model()

def checkpoints(tag,seed):
    teacher=SRC/f'{tag}_s{seed}'/'teacher'
    estimator=SRC/'post'/f'{tag}_s{seed}'/'models/gaussian'
    tf,af=[read(f/'fit.json') for f in (teacher,estimator)]
    assert tf['sha256']==sha(teacher/'policy.msgpack')==af['teacher_sha256']
    assert af['sha256']==sha(estimator/'model.msgpack')
    return restored(teacher/'policy.msgpack'),restored(estimator/'model.msgpack'),T.TaskSettings(**tf['settings']),tf['sha256'],af['sha256']

def codes(ctrl,settings,x,tag):
    if tag.startswith('goal'): x=j.asarray(x).at[:,1:].set(0.)
    return T.encode_context(ctrl,j.asarray(x).reshape(len(x),18)/1.5,settings)

def draws(p,sp):
    stream=101+SPLITS.index(sp)
    x,b,q=p.scenarios(ES,stream,N,sp)
    ck,_,ak=jax.random.split(key(ES,stream+100),3)
    ep=jax.random.normal(ak,(N,K,H,2))
    ids=jax.random.randint(ck,(N,K,(H+7)//8),0,16)[:,:,0]
    blind=jax.random.randint(key(ES,stream+200),(N,K),0,4096)
    return j.asarray(x),j.asarray(b),j.asarray(q),ep,ids,blind

def bank():
    return point_layouts(np.random.default_rng([ES,371]),4096,-.5)

def repeat(x,num):
    return j.tile(x,(num,)+(1,)*(x.ndim-1))

def proposal(model,cond,ix):
    half=jax.random.normal(jax.random.PRNGKey(20261212),(8,32))
    eps=j.concatenate([half,-half])[ix]
    z=samples(model['params'],'gaussian',cond,eps[:,None,:],16)
    return decode(z,model['stats'])[0][:,0]

def adaptive(p,settings,n_arms=2):
    n=N*n_arms
    row=j.arange(n)
    @jax.jit
    def run(ctrl,model,x,b,q,eps,ids,table):
        x,b,q=[repeat(a,n_arms) for a in (x,b,q)]
        home,state=p.start(x,b,q)
        buffer=j.zeros((n,K,32),j.float32)
        def move(carry,t):
            s,prev,e,cache,book,neighbors=carry
            ep=j.minimum(s.episode,K-1)
            h,cache=net.cached_sequence(model['params']['encoder'],model['spectral'],model['stats']['norm'],p.frame(s,b,prev),cache,t)
            start=(s.step==0)&(s.episode<K)
            def refresh():
                z=proposal(model,j.concatenate((h,p.evidence_features(e)),-1),ids[row%N,ep])
                nn=j.argmin(j.sum(table**2,1)[None]-2*(z@table.T),1)
                return (book.at[row,ep].set(j.where(start[:,None],z,book[row,ep])),
                    neighbors.at[row,ep].set(j.where(start,nn,neighbors[row,ep])))
            book,neighbors=jax.lax.cond(start.any(),refresh,lambda:(book,neighbors))
            z=j.where((row<N)[:,None],book[row,ep],table[neighbors[row,ep]])
            mu,ls=T.action_from_code(ctrl,p.public(s,b),z,settings)
            action=j.tanh(mu+j.exp(ls)*eps[row%N,ep,j.minimum(s.step,H-1)])
            nxt,ev=p.step(s,home,x,b,action)
            info=(ep,ev.valid,ev.reward,ev.cost,ev.ended,j.isfinite(action).all(-1))
            return (nxt,p.feedback(ev),p.evidence_update(e,ev),cache,book,neighbors),info
        init=(state,p.initial_feedback(n),p.evidence_start(n),net.init_cache(n,K*H+1),buffer,j.full((n,K),-1,j.int32))
        final,info=jax.lax.scan(move,init,j.arange(K*H))
        return final[-2],final[-1],info
    return run

def playback(p,settings):
    @jax.jit
    def run(ctrl,x,b,q,eps,book):
        num=book.shape[0]
        x,b,q=[repeat(a,num) for a in (x,b,q)]
        home,state=p.start(x,b,q)
        row=j.arange(len(b))
        def move(s,_):
            ep=j.minimum(s.episode,K-1)
            z=book[row//N,row%N,ep]
            mu,ls=T.action_from_code(ctrl,p.public(s,b),z,settings)
            action=j.tanh(mu+j.exp(ls)*eps[row%N,ep,j.minimum(s.step,H-1)])
            nxt,ev=p.step(s,home,x,b,action)
            return nxt,(ep,ev.valid,ev.reward,ev.cost,ev.ended,j.isfinite(action).all(-1))
        return jax.lax.scan(move,state,None,length=K*H)[1]
    return run

def aggregate(trace):
    i,valid,r,c,end,finite=map(np.asarray,trace)
    assert finite.all() and (end.sum(0)==K).all() and np.isfinite(c).all()
    def collect(v):
        a=np.zeros((i.shape[1],K),np.float64)
        np.add.at(a,(np.arange(len(a))[None],i),np.where(valid,v,0))
        assert np.array_equal(a,np.rint(a))
        return a.reshape(-1,N,K).astype(np.int16)
    r,c,l=map(collect,(r,c,valid))
    assert np.isin(r,[0,1]).all() and ((l>=1)&(l<=H)).all() and (l[r==0]==H).all()
    assert ((c>=0)&(c<=5*l)).all()
    return np.stack([r,c,l])

def store(path,names,v,x,b,q,**kwargs):
    assert v.shape==(3,len(names),N,K)
    save(path,names=names,reward=v[0],cost=v[1],length=v[2],layouts=x,budgets=b,seeds=q,eval_seed=ES,K=K,H=H,**kwargs)
    note(path.name,[(m,round(r.sum(1).mean(),3),round(c.mean(),2),round(100*(c>np.asarray(b)[:,None]).mean(),2)) for m,r,c in zip(names,v[0],v[1])])

def main(s):
    assert jax.default_backend()=='gpu'
    proto=Protocol('darkpoint',K,H)
    active=static=None
    layouts=bank()
    for tag in ['goal','raw']:
        d=OUT/f'{tag}_{s}'
        d.mkdir(exist_ok=True)
        ctrl,model,cfg,tc,ac=checkpoints(tag,s)
        if active is None:active,static=adaptive(proto,cfg),playback(proto,cfg)
        table=codes(ctrl,cfg,layouts,tag)
        for sp in SPLITS:
            path=d/f'{sp}.npz'
            if path.exists():continue
            x,b,q,eps,ids,blind=draws(proto,sp)
            truth=codes(ctrl,cfg,x,tag)
            note(s,tag,sp,'online')
            book,nn,trace=active(ctrl,model,x,b,q,eps,ids,table)
            y=aggregate(trace)
            assert (np.asarray(nn)>=0).all() and np.isfinite(book).all()
            np.testing.assert_allclose(book[:N,0],book[N:,0],atol=1e-5)
            np.testing.assert_array_equal(nn[:N,0],nn[N:,0])
            spread=lambda z:j.broadcast_to(z[:,None],(N,K,32))
            record=j.stack((spread(table[blind[:,0]]),table[blind],spread(truth),table[nn[:N]],book[:N]))
            note(s,tag,sp,'playback')
            y=np.concatenate([y,aggregate(static(ctrl,x,b,q,eps,record))],1)
            np.testing.assert_array_equal(y[:,2,:,0],y[:,3,:,0])
            np.testing.assert_array_equal(y[:,1,:,0],y[:,5,:,0])
            note('replay differences',np.count_nonzero(y[:,0]!=y[:,-1]))
            store(path,A,y,x,b,q,proposals=book.reshape(2,N,K,32),nearest=nn.reshape(2,N,K),bank_codes=table,
                  bank_layouts=layouts,true_code=truth,blind=blind,ids=ids,teacher_sha=tc,adapter_sha=ac,source=sha(__file__))
    note('complete',s)

if __name__=='__main__':main(int(sys.argv[1]))
