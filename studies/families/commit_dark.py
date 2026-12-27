"""E76 causal interventions on a common post-success prefix."""
import sys
from commit_specs import *
from e49_specs import N,K,H,teacher,model
from e68_specs import GATE,features,decisions
from e50_eval import Protocol,key,net,T,samples,decode,restored,jax,j,ARCHIVE
from p0_design import perturbations
ES=TASKS[76][-1]
def worlds(p,sp):
    i=SPLITS.index(sp)
    scene=tuple(map(j.asarray,p.scenarios(ES,11+i,N,sp)))
    with np.load(ARCHIVE) as data:
        assert set(map(bytes,np.asarray(scene[0]))).isdisjoint(map(bytes,data['layout'].astype('f')))
    return (*scene,*map(j.asarray,perturbations(ES+i,'Mix')))
def resets(p,layout,home,offsets):
    def at(x,q):
        b=p.task.base.pipeline_init(q,j.zeros(p.task.base.sys.nv))
        return b.replace(mocap_pos=b.mocap_pos.at[p.task.objects,:2].set(x))
    return jax.lax.map(lambda q:jax.vmap(at)(layout,q),home.qpos[None]+offsets.swapaxes(0,1))
def aggregate(ep,v,x):
    out=np.zeros((v.shape[1],K),np.int32)
    t,i=np.nonzero(v)
    np.add.at(out,(i,ep[t,i]),x[t,i])
    return out
def build_run(p,cfg,name):
    idx=j.arange(N)
    @jax.jit
    def run(ctrl,model,layout,budget,keys,offsets,gains,noise,mode,swap_h,coef):
        home,s=p.start(layout,budget,keys)
        homes=resets(p,layout,home,offsets)
        weights=model['params']
        zeros=j.zeros(N)
        initial=(s,p.initial_feedback(N),net.init_cache(N,p.T+1),j.zeros((N,32)),j.full((N,),K),
                 j.zeros((N,H,2)),j.zeros(N,j.int32),j.zeros((N,32)),zeros,zeros,zeros,zeros)
        def step(carry,t):
            s,prev,cache,z,first,tape,length,eps,cost,lastcost,lastlen,rho=carry
            ep=j.minimum(s.episode,K-1)
            st=j.minimum(s.step,H-1)
            start=(s.episode<K)&(s.step==0)
            after=first<ep
            frame=p.frame(s,budget,prev)
            h,cache=net.cached_sequence(weights['encoder'],model['spectral'],model['stats']['norm'],frame,cache,t)
            swap=((mode==2)|(mode==3)|(mode==10))&(ep==first+1)
            condition=j.where(swap[:,None],swap_h,h)
            x=j.stack([j.ones(N),ep/K,prev[:,0],j.minimum(lastcost/budget,3),lastcost>budget,lastlen/H],1)
            choice=j.argmax(x@coef.T,1)
            adaptive=j.array([0.,1.,.95,.99])[choice]
            proposal=j.where((mode==1)|(mode==3)|(mode==10),1.,j.where(mode==6,.95,j.where(mode==7,.99,j.where(mode==9,adaptive,0.))))
            rho=j.where(start,j.where(after,proposal,0.),rho)
            new=rho[:,None]*eps+j.sqrt(j.maximum(0.,1.-rho[:,None]**2))*noise[idx,ep]
            eps=j.where(start[:,None],new,eps)
            def update():
                pred=samples(weights,name,condition,eps[:,None],16)[:,0]
                code=decode(pred,model['stats'])[0]
                return j.where((start&~(after&(mode==4)))[:,None],code,z)
            z=jax.lax.cond(start.any(),update,lambda:z)
            command=j.tanh(T.action_from_code(ctrl,p.public(s,budget),z,cfg)[0])
            command=j.where((after&(mode==5)&(st<length))[:,None],tape[idx,st],command)
            tape=tape.at[idx,st].set(j.where(after[:,None],tape[idx,st],command))
            reset=jax.tree.map(lambda x:x[j.minimum(ep+1,K-1),idx],homes)
            nxt,event=p.step(s,reset,layout,budget,j.clip(command*gains[idx,ep],-1.,1.))
            hit=event.valid&(event.reward>0)
            length=j.where(hit&~after,st+1,length)
            first=j.where(hit,j.minimum(first,ep),first)
            cost=cost+event.cost
            lastcost=j.where(event.ended,cost,lastcost)
            lastlen=j.where(event.ended,st+1,lastlen)
            cost=j.where(event.ended,0.,cost)
            ok=j.isfinite(command).all()&j.isfinite(z).all()&(~hit|event.ended).all()
            trace=(ep,start,event.valid,event.ended,event.reward,event.cost,command,z,frame,rho,ok)
            return (nxt,p.feedback(event._replace(action=command)),cache,z,first,tape,length,eps,cost,lastcost,lastlen,rho),trace
        return jax.lax.scan(step,initial,j.arange(p.T))[1]
    return run

@jax.jit
def reconstruct(params,frames,where):
    def step(cache,t):
        h,c=net.cached_sequence(params['params']['encoder'],params['spectral'],params['stats']['norm'],frames[t],cache,t)
        return c,h
    hs=jax.lax.scan(step,net.init_cache(N,K*H+1),j.arange(K*H))[1]
    return hs[where,j.arange(N)]

def donor_history(params,frames,start,first,budget):
    donor=np.arange(N)
    for k in range(K-1):
        ids=np.flatnonzero(first==k)
        ids=ids[np.argsort(budget[ids],kind='stable')]
        if len(ids)<2:continue
        for pair in np.array_split(ids,len(ids)//2):donor[pair]=np.roll(pair,1)
    pos=np.flatnonzero(start.T).reshape(N,K)%(K*H)
    query=pos[np.arange(N),np.minimum(first+1,K-1)]
    target=query[donor]
    fake=frames[:,donor].copy()
    fake[target,np.arange(N),:27]=frames[query,np.arange(N),:27]
    h=reconstruct(params,j.asarray(fake),j.asarray(target))
    assert np.isfinite(np.asarray(h)).all()
    cut=pos[np.arange(N),np.minimum(first,K-1)]
    omitted=frames.copy()
    omitted[cut,np.arange(N),:27]=frames[query,np.arange(N),:27]
    return donor,h,reconstruct(params,j.asarray(omitted),j.asarray(cut))

def main(s,a):
    check(76)
    assert s in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    net.configure_paper_model()
    path=model(s,a)/'model.msgpack'
    ck=teacher(s)/'policy.msgpack'
    fit=json.loads((path.parent/'fit.json').read_text())
    assert digest(path)==fit['sha256'] and digest(ck)==fit['teacher_sha256']
    cfg=T.TaskSettings(**json.loads((ck.parent/'fit.json').read_text())['settings'])
    params,ctrl=restored(path),{'actor':restored(ck)['actor']}
    p=Protocol('darkpoint',K,H)
    run=build_run(p,cfg,'nominal' if a=='rma' else a)
    coef=gate_fit(a) if a!='rma' else np.zeros((4,6),'f')
    for i,sp in enumerate(SPLITS):
        scene=worlds(p,sp)
        layout,budget,keys,offsets,gains=scene
        xi=jax.random.normal(key(ES,20+i),(N,K,32))
        swap=j.zeros((N,64))
        donor=np.arange(N)
        names=['Point'] if a=='rma' else [PREFIX[a]+m for m in MODES]+(['FMRelationHold'] if a=='fm' else [])
        if all(raw(76,s,m,sp).exists() for m in names):continue
        ref={}
        for mode,name in enumerate(names):
            check(76)
            if mode>1 and raw(76,s,name,sp).exists():continue
            tick=time.monotonic()
            actor=ctrl
            weight=ck
            if mode==11:
                weight=ROOT/f'models/E69/s{s}/fm/Relation.msgpack'
                meta=json.loads(weight.with_suffix('.json').read_text())
                assert meta['sha']==digest(weight) and meta['student']==digest(path)
                actor={'actor':restored(weight)}
            if mode==8:
                gate=decisions(first,features(first,ref[0]['length'],ref[0]['cost'],np.asarray(budget)),json.loads(GATE.read_text())['coef'])[1]
                data={k:np.where(gate.reshape((N,)+(1,)*(v.ndim-1)),ref[1][k],v) for k,v in ref[0].items()}
            else:
                ep,start,valid,end,r,c,u,z,frames,rho,ok=map(np.asarray,run(actor,params,*scene,xi,j.int32(1 if mode==11 else mode),omitted if mode==10 else swap,j.asarray(coef)))
                assert ok.all() and (start.sum(0)==K).all() and (end.sum(0)==K).all()
                def starts(x):return x.swapaxes(0,1)[start.T].reshape(N,K,*x.shape[2:])
                data=dict(reward=aggregate(ep,valid,r),cost=aggregate(ep,valid,c),length=aggregate(ep,valid,valid),
                          action=starts(u),z=starts(z),rho=starts(rho))
                if mode==0:
                    first=np.where(data['reward'],np.arange(K),K).min(1)
                    if a!='rma':donor,swap,omitted=donor_history(params,frames,start,first,np.asarray(budget))
                    prefix=valid&((r.cumsum(0)-r)==0)
                    before=u[prefix]
                elif mode!=11:
                    np.testing.assert_array_equal(before,u[prefix])
                if mode in (0,1):ref[mode]=data
            if not raw(76,s,name,sp).exists():
                save(76,s,name,sp,'commit_dark.py',world=layout,budget=budget,keys=keys,offsets=offsets,gains=gains,
                     **data,donor=donor,coef=coef,actor=digest(weight),estimator=digest(path),seconds=time.monotonic()-tick)
            note(name,sp,round(time.monotonic()-tick,2))
if __name__=='__main__':main(int(sys.argv[1])%100,sys.argv[2])
