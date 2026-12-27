"""E13. Swap actors, updating both caches on the same realized public history."""
import sys
import jax
import jax.numpy as j
import numpy as np
from student_eval import prepare, Protocol, key, g, net, N, H, K
from common import SC, SPLITS, SEEDS, write, digest

EXP='E13'
proto=Protocol('darkpoint',K,H)

@jax.jit
def run(a,b,layout,budget,seeds,rng,switch):
    _,_,ak=jax.random.split(rng,3)
    noise=jax.random.normal(ak,(N,K,H,2))
    home,state=proto.start(layout,budget,seeds)
    def apply(p,features,cache,i):
        h,c=net.cached_sequence(p['params'],p['spectral'],p['input_norm'],features,cache,i)
        mu,ls=net.actor_distribution(p['params'],'actor',h,primary=True)
        return c,mu,ls
    both=jax.tree.map(lambda v,w:j.stack([v,w]),a,b)
    def step(carry,i):
        s,f,e,caches=carry
        frame=proto.frame(s,budget,f)
        features=g.p.scared_frame(frame,proto.evidence_features(e),proto.action)
        caches,means,logs=jax.vmap(apply,in_axes=(0,None,0,None))(both,features,caches,i)
        mu,mu1=means
        ls,ls1=logs
        ep=j.minimum(s.episode,K-1)
        st=j.minimum(s.step,H-1)
        alt=(switch & (ep==5))[:,None]
        u=noise[j.arange(N),ep,st]
        act=j.tanh(j.where(alt,mu1,mu)+j.exp(j.where(alt,ls1,ls))*u)
        nxt,ev=proto.step(s,home,layout,budget,act)
        hit=ev.valid & (ev.reward>0)
        ok=j.isfinite(act).all() & j.all(~hit | ev.ended)
        return (nxt,proto.feedback(ev),proto.evidence_update(e,ev),caches),(ep,ev.valid,hit,ev.cost,ev.ended,ok)
    init=(state,proto.initial_feedback(N),proto.evidence_start(N),jax.tree.map(lambda x:j.stack([x,x]),net.init_cache(N,proto.T+1)))
    return jax.lax.scan(step,init,j.arange(proto.T))[1]

def load(seed):
    name,p,_,h,_=next(prepare(seed,'reference'))
    assert name=='scared'
    return p,h

def main(seed):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    alt=SEEDS[(SEEDS.index(seed)+1)%3]
    a,ha=load(seed)
    b,hb=load(alt)
    assert ha!=hb
    for sp in SPLITS:
        es=SC[EXP][-1]-100*(sp=='dev')
        stream=102 if sp=='OOD' else 101
        x,budget,q=proto.scenarios(es,stream,N,'OOD' if sp=='OOD' else 'ID')
        def eval_one(weights,switch):
            out=np.stack(g.summarize(run(a,weights,x,budget,q,key(es,stream+100),j.array(switch))))
            print(sp, 'switch' if switch else 'base', 'finished',flush=True)
            return out
        base=eval_one(b,False)
        aa=seed==42 and sp=='dev'
        if aa:
            np.testing.assert_array_equal(base,eval_one(a,True))
        r,c,l=np.stack([base,eval_one(b,True)],axis=1)
        write(EXP,seed,sp,r,l,dict(base=ha,other=hb,alt_seed=alt,code=digest(__file__),aa=aa),
              cost=c,budget=budget,world=x,world_key=q)
if __name__=='__main__':
    main(int(sys.argv[1]))
