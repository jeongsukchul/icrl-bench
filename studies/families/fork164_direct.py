"""Reconstruct E163 and branch full-history policies at episode boundaries."""
import sys
import jax
import jax.numpy as j
from fork164_spec import *
from prefix_run import load_model
from prefix_model import Agent,encode,append
from control_run import Game,params
from event_audit import Replay

def game(s):
    guard(s)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    g=Game(82,s)
    for sp in SPLITS:
        a=anchor(s,sp)
        np.testing.assert_array_equal(a['world'],g.sets[sp]['world'])
        g.sets[sp]['keys']=a['keys']
    return g

def replay(g,runner,actor,sp):
    a=anchor(g.s,sp)
    chunks=[]
    for b in range(0,N,64):
        ix=np.arange(b,b+64)
        p=dict(actor=actor,code=a['z'][ix])
        r,c,y,l,_,x=runner(p,sp,ix,K,0,ES+SPLITS.index(sp)+b*2)
        for key,v in [('reward',r),('success',y),('length',l),('action',x[:,:,0,57:63].argmax(-1))]:
            np.testing.assert_allclose(v,a[key][ix],atol=1e-6)
        chunks.append(x)
    note('replay',g.s,sp,'verified')
    return np.concatenate(chunks),a

def pack(x,l):
    valid=np.arange(H)<l[...,None]
    # Stable compaction; no later transition is copied into an earlier prefix.
    ans=np.zeros_like(x).reshape(len(x),K*H,-1)
    for i in range(len(x)):ans[i,:l[i].sum()]=x[i][valid[i]]
    before=l.cumsum(1)-l
    return ans,before.astype('i')

class Branch:
    def __init__(self):
        self.model=Agent('DPT',64,6,False,K*H)
    def init(self,n):
        return j.zeros((n,K*H,32)),j.zeros(n,j.int32),j.int32(-1)
    def act(self,p,st,q,rng,ep,mode):
        mem,num,last=st
        def restore(_):
            start=p['before'][:,ep]
            return j.where((j.arange(K*H)<start[:,None])[...,None],p['memory'],0.),start
        mem,num=jax.lax.cond(ep==last,lambda _:(mem,num),restore,None)
        logits=self.model.policy.apply(p['policy'],mem,j.arange(K*H)<num[:,None],q,j.zeros((len(q),0,1)))
        ak=jax.random.split(rng)[1]
        ak=jax.lax.cond(mode==0,lambda _:ak,lambda _:jax.random.fold_in(ak,mode),None)
        # Return memory only to update(), never retained in the rollout trace.
        return jax.random.categorical(ak,logits),(mem,num)
    def update(self,p,state,ep,tok,valid,success,mem):
        return (*append(mem,encode(p['polmem'],tok),valid),ep)

def direct(s):
    g=game(s)
    ref=g.make_roll(Replay(g,None,65),False)
    actor=params(94,s,'Adapt')
    runner=g.make_roll(Branch(),False)
    for sid,sp in enumerate(SPLITS):
        x,a=replay(g,ref,actor,sp)
        for m in DIRECT:
            if raw(164,s,m,sp).exists():continue
            p=load_model(modeldir(82,s)/(m+'.msgpack'))
            blocks=[]
            for b in range(0,N,64):
                ix=np.arange(b,b+64)
                flat,before=pack(x[ix],a['length'][ix])
                inp=dict(**p,memory=encode(p['polmem'],j.asarray(flat)),before=before)
                reps=[]
                for rep in range(R):
                    guard(s)
                    r,c,y,l=runner(inp,sp,ix,K,rep,ES+sid+2*b)
                    assert np.array_equal(r>0,y)
                    reps.append((r,l))
                blocks.append([np.stack(v,-1) for v in zip(*reps)])
                note(s,m,sp,b,'done')
            r,l=(np.concatenate(v) for v in zip(*blocks))
            with np.load(raw(163,s,m,sp)) as orig:
                for name,v in [('reward',r),('length',l)]:
                    np.testing.assert_allclose(v[:,0,0],orig[name][:,0],atol=1.e-6)
            save(s,m,sp,reward=r,length=l,world=a['world'],keys=a['keys'])
if __name__=='__main__':direct(int(sys.argv[1]))
