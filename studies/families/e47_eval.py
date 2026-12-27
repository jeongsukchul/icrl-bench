"""E47. Paired CRAX DarkPoint evaluation with a public evidence filter."""
import sys,hashlib,time
from pathlib import Path
BASE=Path(__file__).resolve().parents[2]/'runs/track_a_1215'
B=BASE/'families_1218'
sys.path.insert(0,str(BASE/'dark_transfer_1217'))
from common_rank import C,K,H,worlds,make_home,build,home,State,step,make_layout,mask_id,MASKS,condition
import jax,jax.numpy as j
import numpy as np

EVAL=tuple(range(2026124701,2026124706))
M,N=5,320
MODES=['Teacher','Exact','Point','Gaussian','FM']
def note(*a): print(time.strftime('%T'),*a,flush=True)
def mlp(p,k,x):
    for i in range(3):
        base=k+str(i)
        x=x@p[base+'w']+p[base+'b']
        if i<2:x={'enc':jax.nn.elu,'act':j.tanh}.get(k,jax.nn.silu)(x)
    return j.tanh(x) if k in ('enc','act') else x

def heads(p,x,w):
    y=mlp(p,'Point',x)
    loc,ls=j.split(mlp(p,'Gaussian',x),2,-1)
    g=loc+j.exp(ls.clip(-5.,2.))*w
    def advance(k,z):
        tau=j.full((*x.shape[:-1],1),k/16,dtype=x.dtype)
        return z+mlp(p,'FM',j.concatenate([x,z,tau],-1))/16
    f=jax.lax.fori_loop(0,16,advance,w)
    return (j.stack([y,g,f])*p['std']+p['mean']).clip(-1,1)

@jax.jit
def check(p,x,w,c,o):
    z=mlp(p,'enc',c)
    return z,mlp(p,'act',j.concatenate([o,z],-1)),heads(p,x,w)
def params(file):
    u=dict(np.load(file))
    p={k:j.array(v) for k,v in u.items() if k in ('mean','std') or k.endswith(('w','b')) and k!='w'}
    y=check(p,u['x'],u['w'],u['c'],u['o'])
    errors=[np.max(abs(np.asarray(a)-b)) for a,b in zip(y,[u['z'],u['expected'],np.stack([u[m+'ref'] for m in MODES[2:]])])]
    note('export maxima',errors)
    assert max(errors)<.0003
    return p

def prepare():
    parts=[worlds(es,sp,32) for es in EVAL for sp in ('ID','OOD')]
    return tuple(j.array(np.concatenate(a,axis=1 if i==4 else 0)) for i,a in enumerate(zip(*parts)))

def simulation(proto):
    task=proto.task
    mode,w,truth=(v.flatten() for v in j.indices((M,N,4),dtype=j.int32))
    row=j.arange(len(w))
    @jax.jit
    def episode(p,data,k,prior,eps,gumbels):
        homes,g,h,b,_=data
        # The learned heads see no sign, only absolute xy and the public layout and mask.
        x=condition(j.broadcast_to(g[:,None,:1],(N,15,1,2)),j.broadcast_to(h[:,None],(N,15,8,2)),j.broadcast_to(MASKS,(N,15,4)))
        learned=heads(p,x,eps)
        full=j.concatenate((g[:,:,None],j.broadcast_to(h[:,None],(N,4,8,2))),2)
        z=mlp(p,'enc',full.reshape(N,4,18)/1.5)
        exact=z[j.arange(N)[:,None],j.argmax(j.where(MASKS[None],gumbels,-j.inf),axis=-1)]
        codes=j.concatenate([exact[None],learned],0)
        layout=make_layout(g,h,w,truth)
        ep=j.full_like(w,k)
        reset=home(task,homes,ep,w,layout)
        st=State(reset,j.zeros_like(w),ep,b[w])
        def move(carry,_):
            state,mask=carry
            live=state.episode<K
            token=j.where((mode==0)[:,None],z[w,truth],codes[j.maximum(mode-1,0),w,mask_id(mask)])
            public=proto.public(state,b[w])
            a=mlp(p,'act',j.concatenate((public,token),-1))
            following,post,hit,cost,end=step(task,state,reset,layout,b[w],a,mask,g[w])
            following=following._replace(episode=j.where(end,K,following.episode))
            ok=post[row,truth]&(~hit|(post.sum(-1)==1))&(~(post&~mask)).all(-1)&j.isfinite(a).all(-1)
            ok&=live|(~hit&~end&(cost==0)&(post==mask).all(-1))
            return (following,post),(hit,cost,end,live,live&(mask.sum(-1)>1),ok.all(),a)
        (_,last),seq=jax.lax.scan(move,(st,prior),None,length=H)
        hit,cost,end,live,amb,ok,cmd=seq
        valid=ok.all()&(end.sum(0)==1).all()&(hit.sum(0)<=1).all()
        stats=j.stack([hit.sum(0),cost.sum(0),live.sum(0),amb.sum(0),mask_id(prior),mask_id(last)],-1)
        return last,stats.reshape(M,N,4,6).astype(j.int16),cmd[0].reshape(M,N,4,2),valid
    return episode

def run(arm):
    assert K==20 and H==75 and jax.default_backend()=='gpu' and len(jax.devices())==1
    note(arm,jax.devices())
    proto=C.Protocol('darkpoint',K,H)
    data=build(prepare(),make_home(proto))
    episode=simulation(proto)
    masktable=np.asarray(MASKS)
    for s in (42,43,44):
        target=B/f'raw/E47-{arm}-{s}.npz'
        if target.exists():continue
        file=B/f'models/E47/{arm}-{s}.npz'
        p=params(file)
        history=[]
        prior=j.ones((M*N*4,4),dtype=bool)
        for k in range(K):
            rng=np.random.default_rng([2026124747,k])
            eps=rng.standard_normal((N,15,32),dtype='f')
            gum=rng.gumbel(size=(N,15,4)).astype('f')
            prior,stats,first,ok=episode(p,data,j.int32(k),prior,eps,gum)
            stats,first,ok=jax.device_get((stats,first,ok))
            assert ok and (stats[...,1]<=5*stats[...,2]).all()
            # Counterfactual true signs that remain indistinguishable must agree.
            before=stats[1:,...,4]
            if not np.array_equal(before[...,None]==before[:,:,None,:],masktable[before]):
                raise ValueError('non-partitioned prior')
            diff=abs(first[1:,:,:,None]-first[1:,:,None,:])
            assert (diff*masktable[before][...,None]).max()<1.e-5
            history.append((stats,first))
            if k==0 or (k+1)%5==0:note(arm,s,k+1,'/20')
        result=np.stack([v[0] for v in history],-2)
        first=np.stack([v[1] for v in history],-2)
        tmp=target.with_suffix('.tmp')
        with tmp.open('wb') as fd:
            np.savez_compressed(fd,stats=result,first=first,modes=MODES,arm=arm,seed=s,eval_seeds=EVAL,
                budget=np.asarray(data[3]),goals=np.asarray(data[1]),hazards=np.asarray(data[2]),
                weights=hashlib.sha256(file.read_bytes()).hexdigest())
        tmp.replace(target)
        note('completed',arm,s,'steps',result[...,2].sum())
if __name__=='__main__':run(sys.argv[1])
