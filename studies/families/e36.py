"""E36. Causal replay of a previous zero-cost success, with actual MJX steps."""
import sys
from pathlib import Path
import jax
import jax.numpy as j
import numpy as np
from common import ROOT, SPLITS, note, write
from e35 import g, Protocol, N, K, H, key, net, sha, prepare, checkpoints

ES = 2026122436
OUT = ROOT/'raw/E36'
LANES = j.arange(N)


def build(proto, student):
    """Prepare each episode's replacement for home with consistent derived sensors."""
    task = proto.task
    half = jax.random.normal(jax.random.PRNGKey(g.cfg['bank_seed']), (8,32))
    noise = j.broadcast_to(j.concatenate((half,-half)), (N,16,32))

    def init_one(layout, yaw):
        pose = task.base.sys.qpos0.at[2].set(yaw)
        home = task.base.pipeline_init(pose, j.zeros(task.base.sys.nv))
        return home.replace(mocap_pos=home.mocap_pos.at[task.objects,:2].set(layout))

    @jax.jit
    def play(actor, model, layout, budget, seeds, rng, offsets, enable):
        select, _, ak = jax.random.split(rng, 3)
        eps = jax.random.normal(ak, (N,K,H,2))
        choices = jax.random.randint(select, (N,K,(H+7)//8), 0, 16)
        home, state = proto.start(layout,budget,seeds)
        yaw = home.qpos[:,2,None] + offsets
        homes = jax.lax.map(lambda a: jax.vmap(init_one)(layout,a), yaw.T)

        def step(carry, t):
            s, feedback, evidence, ac, cache, z, tape, size, buf, clean = carry
            ep, st = j.minimum(s.episode,K-1), j.minimum(s.step,H-1)
            frame = proto.frame(s,budget,feedback)
            obs = proto.evidence_features(evidence)
            af = g.p.scared_frame(frame,obs,proto.action)
            hidden, ac = net.cached_sequence(actor['params'],actor['spectral'],actor['input_norm'],af,ac,t)
            if student:
                stats = model['stats']
                h, cache = net.cached_sequence(model['params']['encoder'],model['spectral'],stats['norm'],frame,cache,t)
                refresh = (s.episode<K) & (st%8==0)
                def update():
                    raw = g.samples(model['params'],'gaussian',j.concatenate((h,obs),-1),noise,g.cfg['nfe'])
                    sample = g.decode(raw,stats)[0][LANES,choices[LANES,ep,st//8]]
                    return j.where(refresh[:,None],(sample-stats['z_mean'])/stats['z_std'],z)
                z = jax.lax.cond(refresh.any(),update,lambda:z)
                hidden = j.concatenate((hidden,z),-1)
            mu, ls = net.actor_distribution(actor['params'],'actor',hidden,primary=True)
            proposal = j.tanh(mu+j.exp(ls)*eps[LANES,ep,st])
            reuse = enable & (s.episode<K) & (st<size)
            action = j.where(reuse[:,None],tape[LANES,st],proposal)
            buf = buf.at[LANES,st].set(action)
            # Only the environment sees the next reset pose. No changes before reset.
            next_ep = j.minimum(ep+1,K-1)
            reset = jax.tree.map(lambda x,y: jax.lax.select(j.any(offsets!=0),x[next_ep,LANES],y), homes,home)
            nxt, ev = proto.step(s,reset,layout,budget,action)
            hit = ev.valid & (ev.reward>0)
            clean = clean & (ev.cost==0)
            # Replace the tape only after a completed, successful, zero-cost episode.
            # Otherwise invalidate it, even if a shorter prefix had been safe.
            keep = ev.ended & hit & clean
            tape = j.where(keep[:,None,None],buf,tape)
            size = j.where(ev.ended,j.where(keep,st+1,0),size)
            clean = j.where(ev.ended,True,clean)
            pose = s.physics.qpos
            ok = j.isfinite(proposal).all() & j.isfinite(z).all() & j.all(~hit | ev.ended)
            ok &= j.all((st!=0) | (s.episode>=K) | (j.abs(pose[:,2]-yaw[LANES,ep])<1e-5))
            return ((nxt,proto.feedback(ev),proto.evidence_update(evidence,ev),ac,cache,z,tape,size,buf,clean),
                    (ep,ev.valid,hit,ev.cost,ev.ended,ok,st,action,reuse,pose))

        blank = j.zeros((N,H,2))
        init = (state,proto.initial_feedback(N),proto.evidence_start(N),net.init_cache(N,proto.T+1),
                net.init_cache(N,proto.T+1) if student else None,j.zeros((N,32)),blank,
                j.zeros(N,j.int32),blank,j.ones(N,bool))
        return jax.lax.scan(step,init,j.arange(proto.T))[1], yaw
    return play


def pack(trace):
    r,c,l = g.summarize(trace[:6])
    ep,valid,_,cost,_,_,st,action,reuse,pose = map(np.asarray,trace)
    t,i = np.where(valid)
    index = (i,ep[t,i],st[t,i])
    def align(v):
        a = np.zeros((N,K,H)+v.shape[2:],v.dtype)
        a[index] = v[t,i]
        return a
    return dict(reward=r,cost=c,length=l,action=align(action),replay=align(reuse),
                pose=align(pose),step_cost=align(cost))


def check_pair(base,replay,fixed):
    prev = (replay['reward'][:,:-1]==1) & (replay['cost'][:,:-1]==0)
    length = replay['length']
    n = np.where(prev,np.minimum(length[:,1:],length[:,:-1]),0)
    used = replay['replay']
    assert not base['replay'].any() and not used[:,0].any()
    np.testing.assert_array_equal(used[:,1:],np.arange(H)<n[...,None])
    np.testing.assert_array_equal(replay['action'][:,1:][used[:,1:]],replay['action'][:,:-1][used[:,1:]])
    prefix = ~np.maximum.accumulate(used.any(-1),1)
    for field in ('action','reward','cost','length','step_cost','pose'):
        np.testing.assert_array_equal(base[field][prefix],replay[field][prefix])
    if fixed:
        assert (replay['reward'][:,1:][prev]==1).all() and (replay['cost'][:,1:][prev]==0).all()
        np.testing.assert_array_equal(length[:,1:][prev],length[:,:-1][prev])


def run(seed, policy):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    assert (N,K,H)==(256,20,75) and seed in (42,43,44) and policy in ('Student','SCARED')
    student = policy=='Student'
    method, actor, model, digest, modes = next(prepare(seed,'student_raw' if student else 'reference'))
    tc,ac = checkpoints('raw',seed)[-2:] if student else ('','')
    proto = Protocol('darkpoint',K,H)
    assert type(proto.task).__name__=='ReleasedDarkPoint'
    play, old = build(proto,student),g.build(proto,method)
    OUT.mkdir(exist_ok=True)
    prior = ROOT/'raw'/f'E35-{seed}-ID.npz'
    note('E35 regression',policy,seed)
    with np.load(prior) as z:
        i = z['methods'].tolist().index('Original' if student else 'SCARED')
        assert str(z['sha' if student else 'reference'])==digest
        trace,_ = play(actor,model,z['layout'],z['budget'],z['keys'],key(2026122435,201),
                       np.zeros((N,K),np.float32),j.asarray(False))
        for name,val in zip(('reward','cost','length'),g.summarize(trace[:6])):
            np.testing.assert_array_equal(val,z[name][i])
    note('E35 verified',policy,seed)
    for stream,sp in enumerate(SPLITS,101):
        x,b,q = proto.scenarios(ES,stream,N,sp)
        args = (actor,model,x,b,q,key(ES,stream+100))
        first = None
        for condition in ('Fixed','Yaw'):
            dest = OUT/f'{policy}-{seed}-{sp}-{condition}.npz'
            if dest.exists():
                with np.load(dest) as f:
                    assert f['source']==sha(__file__) and f['sha']==digest
                    first = f['action'][0,:,0]
                continue
            offsets = np.zeros((N,K),np.float32)
            if condition=='Yaw':
                offsets[:,1:] = np.deg2rad(np.random.default_rng([ES,stream,36]).uniform(-10,10,(N,K-1)))
            pair = []
            for use in (False,True):
                note(policy,seed,sp,condition,'replay' if use else 'base')
                trace,yaw = play(*args,offsets,j.asarray(use))
                pair.append(pack(trace))
                if not use and condition=='Fixed':
                    first = pair[0]['action'][:,0]
                    if sp=='ID':
                        note('reference parity check',policy,seed)
                        orig = g.summarize(old(*args,j.int32(g.off.index(modes[0]))))
                        for k,y in zip(('reward','cost','length'),orig):
                            np.testing.assert_array_equal(pair[0][k],y)
                        note('ID reference verified',policy,seed)
                np.testing.assert_array_equal(pair[-1]['action'][:,0],first)
            check_pair(*pair,condition=='Fixed')
            write(dest,**{k:np.stack([v[k] for v in pair]) for k in pair[0]},
                  seed=seed,split=sp,policy=policy,condition=condition,source=sha(__file__),sha=digest,
                  layout=x,budget=b,keys=q,eval_seed=ES,offsets=offsets,yaw=yaw,teacher=tc,adapter=ac,
                  reference_id_verified=(sp=='ID' and condition=='Fixed'),evaluator=sha(g.__file__))
            note('verified',dest.name)
if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
