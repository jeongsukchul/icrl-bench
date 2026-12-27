"""Host simulators with public transition memory resident on the assigned device."""
import ctypes as ct
from collections import deque
import random
import numpy as np
import jax
import jax.numpy as j
from prefix_spec import ROOT,SPLITS
from prefix_world import key

def lake_arrays(w):
    grid=np.array([[list(r) for r in m] for m in w.task])
    tiles=(grid=='G').astype('i')-(grid=='H')
    oracle=np.zeros_like(tiles)
    slip=np.empty((w.n,10,36),bool)
    for i,g in enumerate(grid):
        q=deque([(5,5)])
        seen=set(q)
        while q:
            x,y=q.popleft()
            for a,(u,v) in enumerate(((1,0),(-1,0),(0,1),(0,-1))):
                p=x-u,y-v
                if min(p)>=0 and max(p)<6 and p not in seen and g[p]!='H':
                    oracle[i,p[0],p[1]]=a
                    seen.add(p)
                    q.append(p)
        assert (0,0) in seen
        for k in range(10):
            rng=random.Random(int((w.starts[i,k,0]+1)*1e9))
            slip[i,k]=[rng.random()<.15 for _ in range(36)]
    return dict(oracle=oracle,tiles=tiles,slip=slip)

def push_setup(g):
    from belief_push import base,metaworld
    b=metaworld.ML1('push-v3',seed=g.es)
    g.tasks={'train':b.train_tasks[:45],'ID':b.test_tasks,'OOD':b.test_tasks}
    g.files=[base('E61',g.s)/f'data{i}.npz' for i in range(45)]
    g.push_z=np.stack([np.load(f)['goal'] for f in g.files])
    g.sets['train']=dict(world=g.push_z)
    for sp in SPLITS:
        poses=np.load(ROOT/f'raw/E61-42-DPT-{sp}.npz')['world']
        assert poses.shape[:2]==(50,10)
        g.sets[sp]=dict(world=poses)

def push_data(g):
    from prefix_run import compact
    x=np.stack([np.load(p)['x'] for p in g.files])
    y=np.stack([np.load(p)['y'] for p in g.files])
    n,k,h=x.shape[:3]
    i,t=np.indices((k,h))
    tm=np.broadcast_to(np.stack([i/k,t/h],-1),(n,k,h,2))
    q=np.concatenate((x[...,:36],tm),-1)
    token=np.concatenate((q,x[...,36:40],(tm[...,1:]>=1-1/h),x[...,-1:]),-1)
    return compact((token.reshape(n,k*h,-1),q.reshape(n,k*h,-1),y.reshape(n,k*h,-1),np.ones((n,k*h),bool)),g.push_z,h)

def reach(w,ix,k,h):
    from commit_transfer import ptr,dep
    n=len(ix)
    lib=ct.CDLL(str(w.library if hasattr(w,'library') else dep/f'prefix_reach{w.d//2}.so'))
    lib.create.restype=ct.c_void_p
    model=ct.c_void_p(w.env.physics.model.ptr._address)
    starts=np.ascontiguousarray(w.starts[ix,k]*[np.pi,np.deg2rad(160)],'d')
    goals=np.ascontiguousarray(w.task[ix],'d')
    lanes=ct.c_void_p(lib.create(model,n,ptr(starts)))
    slots=max(6,w.d)
    obs=np.empty((n,8+slots))
    labels=np.empty((n,2))
    rewards=np.empty(n)
    hit=np.empty(n)
    try:
        for t in range(h):
            lib.query(model,lanes,n,t,ptr(goals),ptr(obs),ptr(labels))
            act=yield np.c_[obs,np.full(n,k/3.)].astype('f'),labels.copy()
            u=np.ascontiguousarray(act,'d')
            lib.advance(model,lanes,n,ptr(goals),ptr(u),ptr(rewards),ptr(hit))
            yield rewards,hit.astype(bool),hit.astype(bool)
    finally:
        if hasattr(w,'progress'):
            count=np.empty(n,np.int32)
            lib.progress(lanes,n,ct.c_void_p(count.ctypes.data))
            w.progress[ix,k]=count
        output=np.empty((n,1+slots))
        lib.finish(lanes,n,ptr(output))

def push(g,sp,ix,k,envs,train):
    from belief_push import SawyerPushV3Policy
    expert=SawyerPushV3Policy()
    obs=[]
    for row,i in enumerate(ix):
        env=envs[row]
        if not train:env._last_rand_vec=g.sets[sp]['world'][i,k].copy()
        obs.append(env.reset(seed=int((g.s if train else g.es)+100*i+k))[0])
        goal=g.push_z[i]*[.1,.05]+[0.,.85] if train else g.sets[sp]['world'][i,k,3:5]
        np.testing.assert_allclose(env._target_pos[:2],goal,atol=1e-6)
    for t in range(g.h):
        public=np.asarray(obs)
        assert not public[:,-3:].any()
        label=np.stack([expert.get_action(np.r_[o[:-3],env._target_pos]).clip(-1,1)
                        for env,o in zip(envs,obs)]) if train else None
        cmd=yield np.c_[public[:,:36],np.full(len(ix),k/g.k),np.full(len(ix),t/g.h)].astype('f'),label
        obs,r,done,tr,info=zip(*(env.step(a.copy()) for env,a in zip(envs,cmd)))
        assert not any(done)
        r=np.asarray(r)
        yield r,np.array([bool(v['success']) for v in info]),r>=10

def python_roll(g,ag,train,offline):
    if not offline:
        act=jax.jit(ag.act)
        update=jax.jit(ag.update,donate_argnums=(1,))
    def collect(params,sp,ix,limit,mode,seed):
        n,k,h=len(ix),g.k,g.h
        rng=np.random.default_rng(seed)
        if not offline:state=ag.init(n)
        if train:
            d=38 if g.e==89 else 9+max(6,g.d)
            recording=getattr(ag,'record_proposal',False)
            data=[np.zeros((n,k*h,size),'f') for size in (2*g.d+g.a if recording else d+g.a+2,d,g.a)]
            valid=np.zeros((n,k*h),bool)
        trace_attempts=getattr(ag,'attempt_trace',False)
        if trace_attempts:
            assert not train and g.e==86
            pairs=np.empty((n,k,2*g.d),'f')
            history=np.empty((n,k,h,19),'f')
        total=np.zeros((n,k))
        successes=np.zeros((n,k),bool)
        envs=[]
        if g.e==89:
            from belief_push import setup
            envs=[setup(g.tasks[sp][i]) for i in ix]
        try:
            for ep in range(limit):
                stream=push(g,sp,ix,ep,envs,train) if envs else reach(g.env[sp],ix,ep,h)
                for t in range(h):
                    i=ep*h+t
                    q,label=next(stream)
                    if offline:
                        a=np.clip(label+rng.normal(0,.18,label.shape),-1,1)
                    else:
                        u,draw=act(params,state,q,key(seed,i),ep,mode)
                        demo = train and (params['demonstrate'] if getattr(ag,'paired_collection',False) else limit==1)
                        a=label if demo else np.asarray(u)
                        if not train and hasattr(ag,"record_estimate"):
                            ag.record_estimate(q,draw)
                    assert np.isfinite(a).all()
                    r,hit,gate=stream.send(a)
                    total[:,ep]+=r
                    successes[:,ep]|=hit
                    token=np.c_[q,a,np.full(n,t==h-1),r/(10 if envs else 1)].astype('f')
                    if trace_attempts:
                        history[:,ep,t]=token
                        if t==0:pairs[:,ep]=np.asarray(draw[0] if getattr(ag,'trace_stats',False) else draw)
                    if not offline:state=update(params,state,ep,token,j.ones(n,bool),gate,draw)
                    if train:
                        data[0][:,i],data[1][:,i],data[2][:,i]=(np.concatenate((np.asarray(draw),a),axis=-1) if recording else token),q,label
                        valid[:,i]=True
                stream.close()
        finally:
            for env in envs:env.close()
        if train:return (*data,valid)
        base=(total,np.zeros_like(total),successes,np.full((n,k),h))
        return (*base,pairs,history) if trace_attempts else base
    return collect
