"""The scorer only sees public history, generated candidates and the event model."""
import jax
import jax.numpy as j
from event_net import Event,events,loss_per,scores
from partial_agent import public,Partial
from control_run import Controller,features
from prefix_world import key

def select(g,head,p,x,l,q,ep,k,bank,arm):
    b=len(x)
    row=j.arange(b)
    e=g.e
    n=j.where(arm<4,4,64)
    if head is None:
        ids=jax.random.randint(k,(b,64),0,len(bank))
        z=bank[ids]
        if e==82:
            goal=jax.nn.one_hot(j.rint(q[:,-7:-2]*15).astype(int),16).reshape(b,-1)
            z=j.tanh(z+(goal@p['w'])[:,None])
    else:
        data=public(e,x,l,j.full((b,),ep),p['w'],q)
        est=Partial(head,g.d,e==82)
        z=jax.vmap(lambda a:est.apply(p['est'],data,int(e==82),a),out_axes=1)(jax.random.split(k,64))
    if e==90:
        # Equal prototype norms, nearest signed permutation is the highest dot product.
        ids=(z@g.rules.T).argmax(-1)
        z=g.rules[ids]
        signature=ids
    else:
        # Fixed projection for a compact duplicate diagnostic, never used to choose.
        signature=z@j.sin(j.arange(g.d,dtype=j.float32)+1.)
    u,y,live=events(e,x,l)
    logits=Event(e).apply(p['net'],u.reshape(b,-1,u.shape[-1]),z)
    nll=loss_per(e,logits,y.reshape(b,-1,y.shape[-1]))
    mat=scores(nll,live.reshape(b,-1))
    active=j.arange(64)<n
    masked=j.where(active,mat,j.inf)
    indices=masked.argmin(-1)
    chosen=indices[:,arm%4]
    code=z[row,chosen]
    tied=(masked==masked.min(-1,keepdims=True)).sum(-1)>1
    diff=(z[row,indices[:,2]]!=z[row,indices[:,3]]).any(-1)
    sig=j.sort(j.where(active,signature,j.inf),axis=-1)
    count=1+((sig[:,1:]!=sig[:,:-1])&active[1:]).sum(-1)
    dist=((code[:,None]-p['ref'])**2).sum(-1).min(-1)**.5
    diag=j.stack([count,diff,tied[:,1],tied[:,2],tied[:,3],dist,
                  mat[row,3,chosen]/j.maximum(l.sum(-1),1),j.isfinite(z).all((1,2))],-1)
    return code,indices,diag,signature,mat

def make(g,head):
    e=g.e
    if e==82:
        def reset(rs,rk):return g.xl.env.reset(g.xl.p.replace(ruleset=rs),rk)
        def step(rs,ts,a):return g.xl.env.step(g.xl.p.replace(ruleset=rs),ts,a)
    @jax.jit
    def run(p,w,bank,seed):
        b=len(w['world'])
        size=8*b
        def repeat(v):return j.tile(v,(8,)+(1,)*(v.ndim-1))
        def flat(a):return a.reshape(size,*a.shape[2:])
        def separate(a):return a.reshape(8,b,*a.shape[1:])
        if e==82:rs=jax.tree.map(repeat,w['rs'])
        def action(q,code,t):
            logits=Controller(e).apply(p['actor'],features(e,q,code))
            # Same categorical action noise as the two Full controls.
            ak=jax.random.split(key(seed,t))[1]
            return jax.vmap(lambda a:jax.random.categorical(ak,a))(separate(logits)).reshape(size)
        def episode(state,ep):
            x,l=state
            if e==90:
                axis=w['order'][:,ep]
                q=j.concatenate([jax.nn.one_hot(axis,3),j.full((b,1),ep/g.k),j.zeros((b,1))],-1)
            else:
                ts=jax.vmap(reset)(rs,repeat(w['keys'][:,ep]))
                def query(obs,t):
                    return j.concatenate([obs.reshape(size,-1)/12.,rs.goal/15.,
                                          j.full((size,1),t/g.h),j.full((size,1),ep/g.k)],1)
                q=query(ts.observation,0)[:b]
            rng=jax.random.fold_in(jax.random.split(key(seed,ep*g.h))[0],g.s)
            def choose(args):
                a,hist,lens=args
                return select(g,head,p,hist,lens,q,ep,rng,bank,a)
            details=jax.lax.map(choose,(j.arange(8),separate(x),separate(l)))
            z=flat(details[0])
            if e==90:
                a=action(repeat(q),z,ep)
                rule=repeat(w['world'])
                r=g.reward[rule,repeat(axis),a].astype(j.float32)
                result=g.outcome[rule,repeat(axis),a]
                tokens=j.concatenate([repeat(q),jax.nn.one_hot(a,6),jax.nn.one_hot(result,8),
                                      j.ones((size,1)),r[:,None]/15],-1)[:,None]
                length=j.ones(size,j.int32)
                hit=r==15
                extra=a
            else:
                def advance(state,t):
                    ts,live=state
                    obs=query(ts.observation,t)
                    a=action(obs,z,ep*g.h+t)
                    nxt=jax.vmap(step)(rs,ts,a)
                    end=nxt.last()
                    tok=j.concatenate((obs,jax.nn.one_hot(a,6),end[:,None],nxt.reward[:,None]),1)
                    return (nxt,live&~end),(j.where(live[:,None],tok,0.),live)
                _,(tokens,valid)=jax.lax.scan(advance,(ts,j.ones(size,bool)),j.arange(g.h))
                tokens=tokens.swapaxes(0,1)
                length=valid.sum(0)
                r=tokens[...,-1].sum(1)
                hit=r>0
                extra=tokens[:,0,57:63].argmax(-1)
            new=x.at[:,ep].set(tokens),l.at[:,ep].set(length)
            return new,(*map(separate,(r,hit,length,extra)),*details)
        init=j.zeros((size,g.k,g.h,21 if e==90 else 65)),j.zeros((size,g.k),j.int32)
        return jax.lax.scan(episode,init,j.arange(g.k))[1]
    return run
