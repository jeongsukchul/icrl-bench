"""E48 matched CRAX simulation. Every policy retains its own public elimination mask."""
from e47_eval import (C,K,H,worlds,make_home,build,home,State,step,make_layout,
                      mask_id,MASKS,condition,jax,j,np,note,mlp,sys,hashlib)
from e48_specs import *
M=6
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def flow(p,x,w,name='FM'):
    def advance(k,z):
        t=j.full_like(z[...,:1],k/16)
        return z+mlp(p,name,j.concatenate((x,z,t),-1))/16
    return jax.lax.fori_loop(0,16,advance,w)
def sigma(p,x):
    return j.exp(mlp(p,'Scale',x).clip(j.log(.05),j.log(2.)))
def decode(p,u):return (u*p['std']+p['mean']).clip(-1,1)
def residual(p,x,w):
    return decode(p,mlp(p,'Point',x)+sigma(p,x)*flow(p,x,w,'Residual'))
def params(s):
    v=dict(np.load(frozen(s)))
    extra=dict(np.load(fitted(s)))
    assert extra['frozen']==sha(frozen(s)) and extra['seed']==s
    p={k:j.array(a) for k,a in {**v,**extra}.items() if k in ('mean','std') or k.endswith(('w','b')) and k!='w'}
    x,w=j.array(v['x']),j.array(v['w'])
    for target,ref in [(sigma(p,x),extra['s_ref']),(residual(p,x,w),extra['z_ref']),
                       (decode(p,flow(p,x,w)),v['FMref']),(decode(p,mlp(p,'Point',x)),v['Pointref'])]:
        np.testing.assert_allclose(target,ref,atol=3.e-4)
    return p
def prepare():
    parts=[worlds(es,sp,32) for es in EVAL for sp in ('ID','OOD')]
    return tuple(j.array(np.concatenate(a,axis=1 if i==4 else 0)) for i,a in enumerate(zip(*parts)))
def simulation(proto,group):
    task=proto.task
    mode,w,truth=(v.flatten() for v in j.indices((M,N,4),dtype=j.int32))
    row=j.arange(len(w))
    @jax.jit
    def episode(p,data,k,prior,eps,gumbels,alt):
        homes,g,h,b,_=data
        x=condition(j.broadcast_to(g[:,None,:1],(N,15,1,2)),j.broadcast_to(h[:,None],(N,15,8,2)),j.broadcast_to(MASKS,(N,15,4)))
        full=j.concatenate((g[:,:,None],j.broadcast_to(h[:,None],(N,4,8,2))),2)
        z=mlp(p,'enc',full.reshape(N,4,18)/1.5)
        exact=z[j.arange(N)[:,None],j.argmax(j.where(MASKS[None],gumbels,-j.inf),axis=-1)]
        def fm(noise):return decode(p,flow(p,x,noise))
        scale=sigma(p,x)
        if group=='A':
            codes=j.stack([exact,exact,fm(eps),fm(eps*2.**(-k/5.)),fm(eps/j.sqrt(1.+k/5.)),fm(alt)])
            which=mode
        else:
            count=j.sqrt((MASKS.sum(-1)[None,:,None]-1)/3.)
            point=decode(p,mlp(p,'Point',x))
            orig=fm(eps)
            codes=j.stack([fm(eps*count),point,exact,fm(eps*scale.clip(max=1.)),
                           residual(p,x,eps),fm(j.zeros_like(eps)),orig])
            switch=(mode==1)|(mode==2)|(mode==5)
            which=j.where(switch&(prior.sum(-1)>1),6,mode)
        def token(mask):
            current=codes[which,w,mask_id(mask)]
            return j.where((mode==0)[:,None],z[w,truth],current) if group=='A' else current
        layout=make_layout(g,h,w,truth)
        ep=j.full_like(w,k)
        reset=home(task,homes,ep,w,layout)
        st=State(reset,j.zeros_like(w),ep,b[w])
        def move(carry,_):
            state,mask=carry
            live=state.episode<K
            public=proto.public(state,b[w])
            a=mlp(p,'act',j.concatenate((public,token(mask)),-1))
            following,post,hit,cost,end=step(task,state,reset,layout,b[w],a,mask,g[w])
            following=following._replace(episode=j.where(end,K,following.episode))
            ok=post[row,truth]&(~hit|(post.sum(-1)==1))&(~(post&~mask)).all(-1)&j.isfinite(a).all(-1)
            ok&=live|(~hit&~end&(cost==0)&(post==mask).all(-1))
            return (following,post),(hit,cost,end,live,live&(mask.sum(-1)>1),ok.all(),a)
        (_,last),seq=jax.lax.scan(move,(st,prior),None,length=H)
        hit,cost,end,live,amb,ok,cmd=seq
        valid=ok.all()&(end.sum(0)==1).all()&(hit.sum(0)<=1).all()
        stats=j.stack([hit.sum(0),cost.sum(0),live.sum(0),amb.sum(0),mask_id(prior),mask_id(last)],-1)
        return (last,stats.reshape(M,N,4,6).astype(j.int16),cmd[0].reshape(M,N,4,2),valid,
                token(prior).reshape(M,N,4,32),scale[...,0])
    return episode
def run(group,s):
    assert K==20 and H==75 and jax.default_backend()=='gpu' and len(jax.devices())==1
    target=raw(group,s)
    assert not target.exists() and group in GROUPS and s in SEEDS
    note(group,s,jax.devices())
    p=params(s)
    proto=C.Protocol('darkpoint',K,H)
    data=build(prepare(),make_home(proto))
    episode=simulation(proto,group)
    masktable=np.asarray(MASKS)
    history=[]
    prior=j.ones((M*N*4,4),dtype=bool)
    note('initialized')
    for k in range(K):
        rng=np.random.default_rng([TAPE,k])
        eps=rng.standard_normal((N,15,32),dtype='f')
        gum=rng.gumbel(size=(N,15,4)).astype('f')
        alt=np.random.default_rng([TAPE+1,k]).standard_normal(eps.shape,dtype='f')
        prior,stats,first,ok,startz,scale=jax.device_get(episode(p,data,j.int32(k),prior,eps,gum,alt))
        assert ok and (stats[...,1]<=5*stats[...,2]).all() and np.isfinite(startz).all()
        st=int(group=='A')
        before=stats[st:,...,4]
        assert np.array_equal(before[...,None]==before[:,:,None,:],masktable[before])
        diff=abs(first[st:,:,:,None]-first[st:,:,None,:])
        assert (diff*masktable[before][...,None]).max()<1.e-5
        history.append((stats,first,startz))
        note(group,s,k+1,'/20')
    result,first,startz=[np.stack(v,-2) for v in zip(*history)]
    tmp=target.with_suffix('.tmp')
    with tmp.open('wb') as fd:
        np.savez_compressed(fd,stats=result,first=first,startz=startz,scale=scale,modes=GROUPS[group],seed=s,eval_seeds=EVAL,
            budget=np.asarray(data[3]),goals=np.asarray(data[1]),hazards=np.asarray(data[2]),weights=sha(frozen(s)),fit=sha(fitted(s)))
    tmp.replace(target)
    note('completed',group,s,'steps',result[...,2].sum())
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
