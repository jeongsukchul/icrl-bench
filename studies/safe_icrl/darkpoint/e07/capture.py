"""E07. Instrumented copy of E05 eval.compiled. Only export extra trace fields."""
from rollout import *
from fit import teacher,METHODS,native,archive,CAP

M=len(METHODS)
assert ES==2026121911
def compiled(proto,settings):
    i=j.arange(M*N)
    ix=j.arange(N)
    init=jax.tree.map(lambda x:j.stack([x]*M),net.init_cache(N,K*H+1))
    @jax.jit
    def run(ctrl,agents,x,b,q,eps,noise,u):
        en,spec,stat,heads=agents
        x,b,q=[repeat(v,M) for v in (x,b,q)]
        home,state=proto.start(x,b,q)
        def step(carry,t):
            s,f,e,cache,book=carry
            ep=j.minimum(s.episode,K-1)
            start=(s.episode<K)&(s.step==0)
            frame=proto.frame(s,b,f).reshape(M,N,-1)
            h,cache=jax.vmap(net.cached_sequence,in_axes=(0,0,None,0,0,None))(en,spec,stat['norm'],frame,cache,t)
            def refresh(book):
                condition=j.concatenate((h,proto.evidence_features(e).reshape(M,N,-1)),-1)
                w=noise[i%N,ep].reshape(M,N,32)
                ur=u[i%N,ep].reshape(M,N)
                outputs=[]
                for k,label in enumerate(METHODS):
                    if label.startswith('gmm'):
                        size=int(label[-1])
                        lw,m,sd=native.MixtureHead(32,components=size).apply(heads[k],condition[k])
                        component=j.minimum((ur[k,:,None]>j.cumsum(j.exp(lw),-1)).sum(-1),size-1)
                        z=m[ix,component]+w[k]*sd[ix,component]
                    else:
                        z=samples(dict(head=heads[k]),label,condition[k],w[k,:,None,:],16)[:,0]
                    outputs.append(decode(z,stat)[0])
                z=j.concatenate(outputs)
                return book.at[i,ep].set(j.where(start[:,None],z,book[i,ep]))
            book=jax.lax.cond(start.any(),refresh,lambda v:v,book)
            mu,ls=T.action_from_code(ctrl,proto.public(s,b),book[i,ep],settings)
            action=j.tanh(mu+j.exp(ls)*eps[i%N,ep,j.minimum(s.step,H-1)])
            nxt,ev=proto.step(s,home,x,b,action)
            info=(ep,ev.valid,ev.reward,ev.cost,ev.ended,j.isfinite(action).all(-1))
            return (nxt,proto.feedback(ev),proto.evidence_update(e,ev),cache,book),(info,frame,proto.evidence_features(e),start)
        initial=(state,proto.initial_feedback(M*N),proto.evidence_start(M*N),init,j.zeros((M*N,K,32)))
        last,trace=jax.lax.scan(step,initial,j.arange(K*H))
        return last[-1],trace
    return run

