"""E37–39. A shared closed-loop evaluator on the E04 Student and SCARED."""
import sys
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from common import ROOT, SPLITS, note, write
from e35 import g, Protocol, key, net, sha, prepare, checkpoints
from p0_design import ES, N, K, H, MODES, POLICIES, SEEDS, perturbations, order

OUT = ROOT/'raw/P0'
LANES = j.arange(N)


def retrieve(state, tape, length, cursor, held):
    # Public x,y, unit forward vector and body-frame velocity.
    offset = j.arange(H)[None,:] - cursor[:,None]
    eligible = ((j.abs(offset)<=4) & (j.arange(H)<length[:,None])
                & (offset>=j.where(held[:,None],0,-1)))
    delta = tape[:,:,:6]-state[:,None,:]
    weights = j.asarray([1.,1.,.2,.2,.10,.10])
    distance = j.sum(j.square(delta*weights),axis=-1)
    score = j.where(eligible, distance + (.015*offset)**2, j.inf)
    best = score.argmin(axis=1)
    return best, score[LANES,best] < .18**2


def avoidance(state, memory, count, proposal, mode):
    # Memory is frozen within each episode. No true hazards or future poses.
    points = j.where(mode==5,j.stack([-memory[:,:,1],memory[:,:,0]],-1),memory)
    delta = state[:,None,:2] - points
    d2 = j.where(j.arange(64)<count[:,None],j.sum(delta**2,-1),j.inf)
    idx = d2.argmin(1)
    d = j.sqrt(d2[LANES,idx])
    outward = delta[LANES,idx]/j.maximum(d[:,None],1e-5)
    outward = j.where(mode==6,j.stack((-outward[:,1],outward[:,0]),-1),outward)
    forward = state[:,2:4]
    along = j.sum(outward*forward,axis=-1)
    side = forward[:,0]*outward[:,1]-forward[:,1]*outward[:,0]
    weight = j.maximum(1.-d/.25,0.)
    change = j.stack([.8*along,.6*side*j.where(proposal[:,0]>=0,1.,-1.)],-1)
    return j.clip(proposal+weight[:,None]*change,-1.,1.), d


def build(proto, student):
    task = proto.task
    half = jax.random.normal(jax.random.PRNGKey(g.cfg['bank_seed']), (8,32))
    noise = j.broadcast_to(j.concatenate((half,-half)),(N,16,32))

    def init_one(layout, pose):
        home = task.base.pipeline_init(pose,j.zeros(task.base.sys.nv))
        return home.replace(mocap_pos=home.mocap_pos.at[task.objects,:2].set(layout))

    @jax.jit
    def play(actor, model, layout, budget, seeds, rng, offsets, gains, mode):
        select,_,ak = jax.random.split(rng,3)
        eps = jax.random.normal(ak,(N,K,H,2))
        choices = jax.random.randint(select,(N,K,(H+7)//8),0,16)
        home,state = proto.start(layout,budget,seeds)
        poses = home.qpos[:,None,:]+offsets
        homes = jax.lax.map(lambda a:jax.vmap(init_one)(layout,a),poses.swapaxes(0,1))

        def step(carry, t):
            (s,feedback,evidence,ac,cache,z,tape,size,buf,clean,cursor,held,closed,
             memory,nmem,recent,nrecent,found) = carry
            ep,st = j.minimum(s.episode,K-1), j.minimum(s.step,H-1)
            frame = proto.frame(s,budget,feedback)
            obs = proto.evidence_features(evidence)
            af = g.p.scared_frame(frame,obs,proto.action)
            hidden,ac = net.cached_sequence(actor['params'],actor['spectral'],actor['input_norm'],af,ac,t)
            if student:
                stats = model['stats']
                h,cache = net.cached_sequence(model['params']['encoder'],model['spectral'],stats['norm'],frame,cache,t)
                refresh = (s.episode<K)&(st%8==0)
                def update():
                    raw = g.samples(model['params'],'gaussian',j.concatenate((h,obs),-1),noise,g.cfg['nfe'])
                    sample = g.decode(raw,stats)[0][LANES,choices[LANES,ep,st//8]]
                    return j.where(refresh[:,None],(sample-stats['z_mean'])/stats['z_std'],z)
                z = jax.lax.cond(refresh.any(),update,lambda:z)
                hidden = j.concatenate((hidden,z),-1)
            mu,ls = net.actor_distribution(actor['params'],'actor',hidden,primary=True)
            proposal = j.tanh(mu+j.exp(ls)*eps[LANES,ep,st])

            # Undo public observation scaling; never use privileged state for control.
            public = frame[:,j.array([12,13,3,6,20,21])]*j.array([1.5,1.5,1.,1.,5.,5.])
            best,near = retrieve(public,tape,size,cursor,held)
            aligned = (mode==2)|(mode==3)
            take = (s.episode<K)&j.where(mode==2,True,st<size)&((mode==1)|(aligned&near&~closed))
            index = j.where(mode==2,best,st)
            avoid,distance = avoidance(public,memory,nmem,proposal,mode)
            intervene = (mode>=4)&~found&(distance<.25)&(s.episode<K)
            action = j.where(take[:,None],tape[LANES,index,6:],
                             j.where(intervene[:,None],avoid,proposal))
            buf = buf.at[LANES,st].set(j.concatenate((public,action),-1))
            next_ep = j.minimum(ep+1,K-1)
            reset = jax.tree.map(lambda x,y:jax.lax.select(j.any(offsets!=0),x[next_ep,LANES],y),homes,home)
            # Physical gain acts after the command. Only commands are fed back.
            applied = j.clip(action*gains[LANES,ep],-1.,1.)
            nxt,ev = proto.step(s,reset,layout,budget,applied)
            ev = ev._replace(action=action)
            hit = ev.valid & (ev.reward>0)
            clean = clean & (ev.cost==0)
            keep = ev.ended & hit & clean
            tape = j.where(keep[:,None,None],buf,tape)
            size = j.where(ev.ended,j.where(keep,st+1,0),size)
            held = ~ev.ended & take & (best<cursor)
            cursor = j.where(ev.ended,0,j.where(take,best+1,cursor))
            closed = j.where(ev.ended,False,closed|~near)
            clean = j.where(ev.ended,True,clean)
            end_xy = proto.sensor(ev)*1.5
            add = ev.valid&(ev.cost>0)&~found
            recent = recent.at[LANES,nrecent%64].set(j.where(add[:,None],end_xy,recent[LANES,nrecent%64]))
            nrecent = nrecent+add.astype(j.int32)
            memory = j.where(ev.ended[:,None,None],recent,memory)
            nmem = j.where(ev.ended,nrecent,nmem)
            ok = j.isfinite(proposal).all() & j.isfinite(z).all() & j.all(~hit|ev.ended)
            ok &= j.all((st!=0)|(s.episode>=K)|(j.abs(s.physics.qpos-poses[LANES,ep]).max(-1)<1e-5))
            ok &= j.isfinite(action).all() & j.isfinite(public).all()
            trace = (ep,ev.valid,hit,ev.cost,ev.ended,ok,st,action,proposal,public,end_xy,
                     j.where(take,index,-1),intervene,applied)
            return ((nxt,proto.feedback(ev),proto.evidence_update(evidence,ev),ac,cache,z,
                     tape,size,buf,clean,cursor,held,closed,memory,nmem,recent,nrecent,found|hit),trace)

        blank = j.zeros((N,H,8))
        mem = j.zeros((N,64,2))
        no = j.zeros(N,bool)
        zero = j.zeros(N,j.int32)
        init = (state,proto.initial_feedback(N),proto.evidence_start(N),net.init_cache(N,proto.T+1),
                net.init_cache(N,proto.T+1) if student else None,j.zeros((N,32)),blank,zero,
                blank,~no,zero,no,no,mem,zero,mem,zero,no)
        return jax.lax.scan(step,init,j.arange(proto.T))[1],poses
    return play


def pack(trace):
    r,c,l = g.summarize(trace[:6])
    ep,valid,_,cost,_,_,st,*items = map(np.asarray,trace)
    t,i = np.where(valid)
    index = (i,ep[t,i],st[t,i])
    def align(v,fill=0):
        a = np.full((N,K,H)+v.shape[2:],fill,v.dtype)
        a[index] = v[t,i]
        return a
    names = ('action','proposal','public','end_xy','source_index','intervene','applied')
    return dict(reward=r,cost=c,length=l,step_cost=align(cost),
                **{k:align(v,-1 if k=='source_index' else 0) for k,v in zip(names,items)})


def run(job):
    seed = job%100
    pol = POLICIES[job//100]
    student = pol=='Student'
    assert seed in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    _,actor,model,digest,_ = next(prepare(seed,'student_raw' if student else 'reference'))
    teacher,adapter = checkpoints('raw',seed)[-2:] if student else ('','')
    proto = Protocol('darkpoint',K,H)
    play = build(proto,student)
    OUT.mkdir(exist_ok=True)
    source,design = sha(__file__),sha(Path(__file__).with_name('p0_design.py'))
    note('regression E36',pol,seed)
    with np.load(ROOT/'raw/E36'/f'{pol}-{seed}-ID-Yaw.npz') as old:
        assert old['sha']==digest
        off = np.zeros((N,K,3),np.float32)
        off[:,:,2] = old['offsets']
        trace,_ = play(actor,model,old['layout'],old['budget'],old['keys'],key(2026122436,201),
                       off,np.ones((N,K,2),np.float32),j.int32(1))
        for field,arr in zip(('reward','cost','length'),g.summarize(trace[:6])):
            np.testing.assert_array_equal(arr,old[field][1])
    note('verified E36 Yaw Replay',pol,seed)
    worlds = {sp:proto.scenarios(ES,stream,N,sp) for stream,sp in enumerate(SPLITS,101)}
    for reset,method in order(seed):
        for stream,sp in enumerate(SPLITS,101):
            dest = OUT/f'{pol}-{seed}-{sp}-{reset}-{method}.npz'
            if dest.exists():
                with np.load(dest) as z:
                    assert z['source']==source and z['design']==design and z['sha']==digest
                continue
            if (ROOT/'STOP').exists() or (ROOT/'PAUSE').exists():raise SystemExit(8)
            note('start',dest.name)
            x,b,q = worlds[sp]
            offsets,gains = perturbations(stream,reset)
            trace,poses = play(actor,model,x,b,q,key(ES,stream+100),offsets,gains,j.int32(MODES.index(method)))
            a = pack(trace)
            np.testing.assert_array_equal(a['cost'],a['step_cost'].sum(-1))
            np.testing.assert_array_equal(a['applied'],np.clip(a['action']*gains[:,:,None,:],-1,1))
            if method!='Base':
                with np.load(OUT/f'{pol}-{seed}-{sp}-{reset}-Base.npz') as base:
                    np.testing.assert_array_equal(base['action'][:,0],a['action'][:,0])
                    if method in ('Replay','Retrieve','Gate'):
                        clean = (base['reward']==1)&(base['cost']==0)
                        prefix = clean.cumsum(1)-clean==0
                        for field in ('reward','cost','length','action'):
                            np.testing.assert_array_equal(base[field][prefix],a[field][prefix])
                        if reset=='Fixed':
                            assert (a['reward'][~prefix]==1).all() and (a['cost'][~prefix]==0).all()
                            np.testing.assert_array_equal(a['length'][:,1:][~prefix[:,1:]],a['length'][:,:-1][~prefix[:,1:]])
            write(dest,**a,layout=x,budget=b,keys=q,offsets=offsets,poses=poses,gains=gains,seed=seed,
                  policy=pol,split=sp,condition=reset,method=method,source=source,design=design,
                  sha=digest,eval_seed=ES,teacher=teacher,adapter=adapter,regression=True)
            note('saved',dest.name)


if __name__=='__main__':
    run(int(sys.argv[1]))
