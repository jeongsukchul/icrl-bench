"""E161 uses E160 geometry and policy. Only the last score head is replaced."""
import jax
import jax.numpy as j
from valid_agent import ScoreAgent, repair, pick, score, public, Controller, features

def rank_scores(net,x,l,z):
    v=score(net,x,l,z)
    # pick floors only head zero at 0.5. Head two retains the unfloored maximum.
    return v.at[:,:,2].set(v[:,:,0])

class Ranked(ScoreAgent):
    def act(self,p,state,q,rng,ep,mode):
        x,cache,l,last=state
        def propose(_):
            base=jax.random.fold_in(rng,p['seed'])
            keys=jax.random.split(base,32)
            if self.n==64:
                keys=j.concatenate([keys,jax.random.split(jax.random.fold_in(base,159),32)])
            def arm(args):
                history,length,rule=args
                if self.est is None:
                    z=p['draws'][:,ep,:self.n]
                else:
                    data=public(80,history,length,j.full((256,),ep),None)
                    z=jax.vmap(lambda a:self.est.apply(p['est'],data,0,a),out_axes=1)(keys[:self.n])
                used=repair(z)
                scores=rank_scores(p['net'],history,length,used)
                sel,ix=pick(used,scores,True)
                return j.concatenate([sel[:,rule],ix.reshape(256,-1),z.reshape(256,-1),
                                      used.reshape(256,-1),scores.reshape(256,-1)],-1)
            arms=(x.reshape(3,256,20,75,34),l.reshape(3,256,20),p['rules'])
            return jax.lax.map(arm,arms).reshape(len(x),-1)
        pair=jax.lax.cond(ep==last,lambda _:cache,propose,None)
        return Controller(80).apply(p['actor'],features(80,q,pair[:,:18])),pair
