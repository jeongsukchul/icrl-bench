"""Frozen policy crossover. Store donor actions once and verify every public prefix."""
import json
import sys
import time

import jax
import jax.numpy as j
import numpy as np

from cross_recheck import (A, BASES, METHODS, NEW, SPLITS, bank, cell, digest, guard,
                           modeldir, out, reference, reuse_direct, seeds, source,
                           task, training, verify_lake, write)
from cross_suite import original
from cross_success import prefix, stamp
from parity_run import Matched, load_model
from parity_world import make
from prefix_world import key


class Capture(Matched):
    cross_tape = True


class Replay(Capture):
    def init(self, n):
        return super().init(n), j.full(n, 999), j.int32(0)

    def act(self, params, st, q, rng, ep, mode):
        mem, first, tick = st
        p, tape = params
        after = ep > first
        old = tape[:, tick]
        def branch():
            return super(Replay, self).act(p, mem, q, rng, ep, mode)[0]
        a = jax.lax.cond(after.any(), branch, lambda: old)
        return j.where(after[:,None] if a.ndim==2 else after, a, old), after

    def update(self, params, st, ep, x, valid, success, proposal):
        mem, first, tick = st
        mem = super().update(params[0], mem, ep, x, valid, success, proposal)
        return mem, j.where(valid & success, j.minimum(first,ep), first), tick+1


def host_roll(g, agent):
    """Use the original Python simulators and preserve all positions in the RNG batch."""
    from prefix_physics import push, reach
    act = jax.jit(agent.act)
    update = jax.jit(agent.update, donate_argnums=(1,))
    def run(params, sp, seed, ref):
        n,k,h = g.n,g.k,g.h
        is_push = g.e==89
        # Unbranched maps have the original trajectory for every receiver.
        ix = np.flatnonzero(ref['success'][:,:-1].any(1)) if is_push else np.arange(n)
        ret,success,length = (ref[u].copy() for u in ('reward','success','length'))
        ret[ix]=0
        success[ix]=False
        actions=np.zeros((n,k,h,g.a),np.float32)
        qdim=38 if is_push else 9+max(6,g.d)
        history=np.zeros((n,k,h,qdim+g.a+2),np.float32)
        if ix.size:
            envs=[]
            if is_push:
                from belief_push import setup
                envs=[setup(g.tasks[sp][a]) for a in ix]
            try:
                state=agent.init(n)
                valid=np.zeros(n,bool)
                valid[ix]=True
                for ep in range(k):
                    stream=push(g,sp,ix,ep,envs,False) if is_push else reach(g.env[sp],ix,ep,h)
                    try:
                        for t in range(h):
                            q=np.zeros((n,qdim),np.float32)
                            q[ix]=next(stream)[0]
                            u,proposal=act(params,state,q,key(seed,ep*h+t),ep,0)
                            a=np.asarray(u)
                            reward, hit, _ =stream.send(a[ix])
                            ret[ix,ep]+=reward
                            success[ix,ep]|=hit
                            # The switch uses the recorded episode success, not a dense reward proxy.
                            ev=np.zeros(n,bool)
                            ev[ix]=hit
                            x=history[:,ep,t]
                            x[ix]=np.c_[q[ix],a[ix],np.full(len(ix),t==h-1),reward/(10 if is_push else 1)]
                            actions[ix,ep,t]=a[ix]
                            state=update(params,state,ep,x,valid,ev,proposal)
                    finally:
                        stream.close()
            finally:
                for env in envs:env.close()
        return ret,np.zeros_like(ret),success,length,actions,history
    return run


def run(i,s,m,phase,donors=METHODS):
    cfg=guard(i)
    e=BASES[i]
    assert s in seeds(i) and m in METHODS and phase in ('collect','replay')
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    if e in (177,195,209):
        from official_env import Alchemy
        g=Alchemy(s)
    else:
        g=make(190 if i==226 else e,s)
    if i in NEW:
        g.n=task(i)[1]
        for split in SPLITS:g.sets[split]=bank(i,split)
    path=modeldir(source(i,m),s)/(m+'.msgpack')
    assert digest(path)==json.loads((out(i)/'weights.json').read_text())[f'{s}/{m}']
    p=load_model(path,training(source(i,m)))
    capture=phase=='collect'
    agent=(Capture if capture else Replay)(g,m)
    host=e in (180,181,185,193)
    roll=host_roll(g,agent) if host else g.make_roll(agent,False)
    _,n,k,h=task(i)
    batch=min(n,16 if k*h>8000 else 64 if k*h>2500 else 128)
    if i in (223,226):batch=256
    for d in ([m] if capture else donors):
        if not capture and d==m:continue
        for sp in SPLITS:
            dst=cell(i,s,d,m,sp)
            if dst.exists():continue
            tic=time.monotonic()
            if i in (224,226) and {d,m}<={'DPT',A}:
                reuse_direct(s,d,m,sp,cfg,i)
                continue
            fresh=i in (223,226) and capture
            ref={} if fresh else reference(i,s,d,sp)
            if not fresh:common=prefix(ref['success'])
            if e==178 and d==A and (out(202)/'check.json').exists():
                prev=original(202,s,m,sp)
                for u in ('world','keys','budget'):
                    np.testing.assert_array_equal(prev[u],ref[u])
                np.testing.assert_array_equal(prev['common'],common)
                write(dst,**dict(prev,donor=d,protocol=cfg['protocol'],reused=202))
                continue
            if not capture:
                with np.load(cell(i,s,d,d,sp)) as f:
                    actions=f['actions']
                    expected=f['stamp']
                assert actions.shape[:3]==(n,k,h) and not actions[~common].any()
                actions=actions.reshape(n,k*h,*actions.shape[3:])
            if host:
                result=roll(p if capture else (p,j.asarray(actions)),sp,cfg['eval_seed'],ref)
            else:
                pieces=[]
                for u in range(0,n,batch):
                    ids=np.arange(u,min(n,u+batch))
                    par=p if capture else (p,actions[ids])
                    pieces.append(roll(par,sp,ids,k,0,cfg['eval_seed']+u))
                result=tuple(map(np.concatenate,zip(*pieces)))
            r,c,y,length,tape,tokens=result
            assert np.isfinite(tokens).all() and np.isfinite(tape).all()
            if i in (223,226):
                verify_lake(g.sets[sp],sp,tape,r,length)
                if fresh:common=prefix(y)
            np.testing.assert_array_equal(prefix(y),common)
            tokens[~common]=0
            hashes=stamp(tokens)
            if not capture:
                np.testing.assert_array_equal(hashes,expected)
            vals=dict(reward=r,success=y,length=length)
            if 'budget' in ref:
                vals.update(cost=c)
            if e in (177,195,209):vals.update(g.extra)
            if e in (180,181,185):vals.update(progress=g.env[sp].progress)
            sel=slice(None) if capture else common
            for field,v in vals.items():
                if fresh:continue
                np.testing.assert_array_equal(v[sel],ref[field][sel],err_msg=field)
            for u in ('world','keys','starts','slip','source','stones','pots','budget'):
                if fresh and u in ('world','starts','slip'):
                    vals[u]=g.sets[sp][u]
                elif u in ref:
                    np.testing.assert_array_equal(ref[u],g.sets[sp][u])
                    vals[u]=ref[u]
            if capture:
                tape[~common]=0
                vals['actions']=tape
            write(dst,seed=s,method=m,donor=d,split=sp,common=common,stamp=hashes,
                  eval_seed=cfg['eval_seed'],protocol=cfg['protocol'],seconds=time.monotonic()-tic,**vals)
            print(time.strftime('%T'),dst.name,round(time.monotonic()-tic,2),flush=True)


if __name__=='__main__':
    i,s,m,phase=int(sys.argv[2]),int(sys.argv[1])%100,sys.argv[4],sys.argv[3]
    run(i,s,m,phase)
