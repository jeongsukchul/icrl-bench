"""One arm at a time, identical public histories until the first positive reward."""
import sys, time, json
from common import SPLITS, note, write
from e50_specs import *
from paired import Protocol, key, net, T, sha, restored, samples, jax, j, np, decode
from e30_train import ARCHIVE
from icrl_bench.context.estimators.native_direct_z import GaussianHead

def build(p,cfg,method):
    rows = j.arange(N)
    name = 'nominal' if method=='rma' else method
    def home_at(layout,pose):
        physics = p.task.base.pipeline_init(pose,j.zeros(p.task.base.sys.nv))
        return physics.replace(mocap_pos=physics.mocap_pos.at[p.task.objects,:2].set(layout))

    @jax.jit
    def run(ctrl,model,layout,budget,keys,noise,offsets,gains,mode):
        home,state=p.start(layout,budget,keys)
        poses=home.qpos[:,None,:]+offsets
        homes=jax.lax.map(lambda v:jax.vmap(home_at)(layout,v),poses.swapaxes(0,1))
        shifted=j.any(offsets!=0)
        weights=model['params']
        init=(state,p.initial_feedback(N),net.init_cache(N,p.T+1),j.zeros((N,32)),
              j.full((N,),K),j.zeros((N,H,2)),j.zeros(N,j.int32))

        def step(carry,t):
            s,prev,cache,z,first,tape,length=carry
            ep=j.minimum(s.episode,K-1)
            st=j.minimum(s.step,H-1)
            start=(s.episode<K)&(st==0)
            frame=p.frame(s,budget,prev)
            h,cache=net.cached_sequence(weights['encoder'],model['spectral'],model['stats']['norm'],frame,cache,t)
            assert frame.shape==(N,34) and h.shape==(N,64)
            after=first<ep
            # Noise index K is independent of all episode draws.
            pick=j.where(after&(mode==1),first,j.where(after&(mode==2),K,ep))
            sigma=(GaussianHead(32).apply(weights['head'],h)[1].mean(-1)
                   if name=='gaussian' else j.zeros(N))
            def update():
                pred=samples(weights,name,h,noise[rows,pick,None,:],16)[:,0]
                code=decode(pred,model['stats'])[0]
                return j.where((start&~(after&(mode==3)))[:,None],code,z)
            z=jax.lax.cond(start.any(),update,lambda:z)
            mu,_=T.action_from_code(ctrl,p.public(s,budget),z,cfg)
            proposal=j.tanh(mu)
            replay=after&(mode==4)&(st<length)
            command=j.where(replay[:,None],tape[rows,st],proposal)
            tape=tape.at[rows,st].set(j.where(after[:,None],tape[rows,st],command))
            applied=j.clip(command*gains[rows,ep],-1.,1.)
            ne=j.minimum(ep+1,K-1)
            reset=jax.tree.map(lambda x,y:jax.lax.select(shifted,x[ne,rows],y),homes,home)
            nxt,event=p.step(s,reset,layout,budget,applied)
            event=event._replace(action=command)
            hit=event.valid&(event.reward>0)
            length=j.where(hit&~after,st+1,length)
            first=j.where(hit,j.minimum(first,ep),first)
            ok=j.isfinite(z).all()&j.isfinite(command).all()&(~hit|event.ended).all()
            ok &= (~start|(j.abs(s.physics.qpos-poses[rows,ep]).max(-1)<1e-5)).all()
            trace=(ep,st,start,event.valid,event.ended,event.reward,event.cost,command,z,pick,replay,sigma,ok)
            return (nxt,p.feedback(event),cache,z,first,tape,length),trace
        return jax.lax.scan(step,init,j.arange(p.T))[1]
    return run

def evaluate(s,method):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and s in SEEDS
    net.configure_paper_model()
    path=model(s,method)/'model.msgpack'
    fit=json.loads((path.parent/'fit.json').read_text())
    ck=teacher(s)/'policy.msgpack'
    assert sha(path)==fit['sha256'] and sha(ck)==fit['teacher_sha256']
    params,ctrl=restored(path),restored(ck)
    cfg=T.TaskSettings(**json.loads((teacher(s)/'fit.json').read_text())['settings'])
    p=Protocol('darkpoint',K,H)
    run=build(p,cfg,method)
    with np.load(ARCHIVE) as archive:
        known={v.tobytes() for v in archive['layout']}
    for sp in SPLITS:
        with np.load(ROOT/f'raw/E49-42-fm-{sp}.npz') as old:
            known.update(v.tobytes() for v in old['layout'])
    for reset in RESETS:
        for sp in reversed(SPLITS):
            i=SPLITS.index(sp)
            target=raw(s,method,sp,reset)
            if target.exists():continue
            layout,budget,keys=map(j.asarray,p.scenarios(ES,11+i,N,sp))
            if reset==RESETS[0]:
                new={v.tobytes() for v in np.asarray(layout)}
                assert len(new)==N and known.isdisjoint(new)
                known.update(new)
            noise=jax.random.normal(key(ES,20+i),(N,K+1,32))
            offsets,gains=shifts(sp,reset)
            result=[]
            for mode,label in enumerate(ARMS[method]):
                if any((ROOT/f).exists() for f in ('PAUSE','STOP')):raise SystemExit(8)
                tick=time.monotonic()
                note('eval',s,sp,reset,label)
                trace=run(ctrl,params,layout,budget,keys,noise,offsets,gains,j.int32(mode))
                ep,st,start,valid,end,r,c,act,z,pick,replay,sigma,ok=map(np.asarray,trace)
                assert ok.all() and (end.sum(0)==K).all() and (start.sum(0)==K).all()
                if mode==0:
                    reference=act.copy()
                    prefix=valid & ((r.cumsum(0)-r)==0)
                else:
                    np.testing.assert_array_equal(act[prefix],reference[prefix])
                t,lane=np.nonzero(valid)
                def aggregate(x):
                    a=np.zeros((N,K),np.int32)
                    np.add.at(a,(lane,ep[t,lane]),x[t,lane])
                    return a
                def starts(x):
                    return x.swapaxes(0,1)[start.T].reshape(N,K,*x.shape[2:])
                commands=np.zeros((N,K,H,2),'f')
                commands[lane,ep[t,lane],st[t,lane]]=act[t,lane]
                result.append((aggregate(r),aggregate(c),aggregate(valid),commands,
                               starts(z),starts(pick),aggregate(replay),starts(sigma)))
                note(label,'seconds',round(time.monotonic()-tick,2))
            names=('reward','cost','length','commands','code','pick','replay','sigma')
            values=dict(zip(names,map(np.stack,zip(*result))))
            write(target,**values,methods=ARMS[method],teacher=sha(ck),student=sha(path),seed=s,
                  eval_seed=ES,reset=reset,offsets=offsets,gains=gains,split=sp,budget=budget,
                  layout=layout,keys=keys,source=sha(REPO/'studies/families/e50_eval.py'),protocol=sha(PROTOCOL))
            note('saved',target)
if __name__=='__main__':
    evaluate(int(sys.argv[1])%100,sys.argv[2])
