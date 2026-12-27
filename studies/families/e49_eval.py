"""History-only DarkPoint. The policy can access only public frames and its own code."""
import sys, time, json
from common import SPLITS, note, write
from e49_specs import *
from paired import Protocol, key, net, T, sha, restored, samples, jax, j, np
from icrl_bench.context.estimators.native_direct_z import decode
from e30_train import ARCHIVE

def build(p,cfg,method):
    name='nominal' if method=='rma' else method
    rows=j.arange(N)
    @jax.jit
    def run(ctrl,model,layout,budget,keys,noise,mode):
        home,state=p.start(layout,budget,keys)
        weights=model['params']
        zero=j.zeros((N,32))
        init=(state,p.initial_feedback(N),net.init_cache(N,p.T+1),zero,j.full((N,),K))
        def step(carry,t):
            s,prev,cache,z,first=carry
            ep=j.minimum(s.episode,K-1)
            start=(s.episode<K)&(s.step==0)
            frame=p.frame(s,budget,prev)
            h,cache=net.cached_sequence(weights['encoder'],model['spectral'],model['stats']['norm'],frame,cache,t)
            assert frame.shape==(N,34) and h.shape==(N,64)
            # first is the index of the first episode with positive public reward.
            after=first<ep
            pick=j.where((mode==4)&after,first,ep)
            scale=j.where(((mode==1)&after)|(mode==2),0.,j.where(mode==3,2.**(-ep/5.),1.))
            def update():
                eps=noise[rows,pick]*scale[:,None]
                pred=samples(weights,name,h,eps[:,None,:],16)[:,0]
                code=decode(pred,model['stats'])[0]
                return j.where(start[:,None],code,z)
            z=jax.lax.cond(start.any(),update,lambda:z)
            mu,_=T.action_from_code(ctrl,p.public(s,budget),z,cfg)
            a=j.tanh(mu)
            nxt,event=p.step(s,home,layout,budget,a)
            first=j.where(event.valid&(event.reward>0),j.minimum(first,ep),first)
            ok=j.isfinite(z).all()&j.isfinite(a).all()&(~((event.reward>0)&~event.ended)).all()
            return (nxt,p.feedback(event),cache,z,first),(ep,start,event.valid,event.ended,
                     event.reward,event.cost,a,z,scale,pick,ok)
        return jax.lax.scan(step,init,j.arange(p.T))[1]
    return run

def evaluate(s,method):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and s in SEEDS
    net.configure_paper_model()
    d=model(s,method)
    path=d/'model.msgpack'
    fit=json.loads((d/'fit.json').read_text())
    ck=teacher(s)/'policy.msgpack'
    assert sha(path)==fit['sha256'] and sha(ck)==fit['teacher_sha256']
    params=restored(path)
    ctrl=restored(ck)
    cfg=T.TaskSettings(**json.loads((teacher(s)/'fit.json').read_text())['settings'])
    p=Protocol('darkpoint',K,H)
    run=build(p,cfg,method)
    with np.load(ARCHIVE) as archive:
        known={v.tobytes() for v in archive['layout']}
    for i,sp in enumerate(SPLITS):
        target=raw(s,method,sp)
        if target.exists():continue
        layout,budget,keys=map(j.asarray,p.scenarios(ES,11+i,N,sp))
        new={v.tobytes() for v in np.asarray(layout)}
        assert len(new)==N and known.isdisjoint(new)
        known.update(new)
        noise=jax.random.normal(key(ES,20+i),(N,K,32))
        result=[]
        reference=None
        for mode,label in enumerate(ARMS[method]):
            if any((ROOT/f).exists() for f in ('PAUSE','STOP')):raise SystemExit(8)
            tick=time.monotonic()
            note('eval',s,sp,label)
            ep,start,valid,end,r,c,act,z,scale,pick,ok=map(np.asarray,run(ctrl,params,layout,budget,keys,noise,j.int32(mode)))
            assert ok.all() and (end.sum(0)==K).all() and (start.sum(0)==K).all()
            if mode==0:
                reference=act.copy()
            if label.endswith(('Hit','Hold')):
                prefix=valid & ((r.cumsum(0)-r)==0)
                np.testing.assert_array_equal(act[prefix],reference[prefix])
            def aggregate(x):
                a=np.zeros((N,K),np.int32)
                np.add.at(a,(np.arange(N)[None,:],ep),x*valid)
                return a
            def starts(x):
                return x.swapaxes(0,1)[start.T].reshape(N,K,*x.shape[2:])
            result.append((aggregate(r),aggregate(c),aggregate(valid),starts(act),starts(z),starts(scale),starts(pick)))
            note(label,'seconds',round(time.monotonic()-tick,2))
        values=dict(zip(('reward','cost','length','first_action','code','scale','pick'),map(np.stack,zip(*result))))
        write(target,**values,methods=ARMS[method],teacher=sha(ck),student=sha(path),seed=s,eval_seed=ES,
              split=sp,budget=budget,layout=layout,keys=keys,source=sha(REPO/'studies/families/e49_eval.py'))
if __name__=='__main__':
    evaluate(int(sys.argv[1])%100,sys.argv[2])
