"""E55–61. Models are shared only for different draw counts from the same estimator."""
import os,sys,time,json,hashlib
import numpy as np
import jax
import jax.numpy as j
import optax
from flax import serialization
from common import ROOT,write,note
from belief_specs import SPECS,SEEDS,FITS,methods,estimator,es,base,raw
from belief_games import Room,Alchemy
from belief_net import Model,Student,policy_loss
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def task(e,s):
    if e<='E57':return Room(e,s)
    if e in ('E58','E62'):return Alchemy(e,s)
    from belief_transfer import create
    return create(e,s)
def key(s,i):return jax.random.fold_in(jax.random.PRNGKey(s),i)
def main(e,s,subset):
    cpu_eval=e=='E61' and os.getenv('BELIEF_CPU_EVAL')=='1'
    assert s in SEEDS and (cpu_eval or (jax.default_backend()=='gpu' and len(jax.devices())==1))
    folder=base(e,s)
    folder.mkdir(parents=True,exist_ok=True)
    name,n,k,h,l,d,a,_=SPECS[e]
    continuous=e in ('E59','E61')
    spec=ROOT/f'reports/{e}/registered.md'
    if e=='E62':
        from belief_games import teacher_path
        assert digest(teacher_path(s)) in spec.read_text()
    note('init',e,s,subset,jax.devices())
    game=task(e,s)
    batch=game.train()
    example=batch(key(s,99881))
    x,mask,q,y,label=example
    assert y.shape==(64,d) and x.shape[:2]==mask.shape
    note('ready',e,[i.shape for i in example])
    def fit(kind,params,loss,steps,validate):
        path=folder/(kind+'.msgpack')
        meta=folder/(kind+'.json')
        if meta.exists():
            old=json.loads(meta.read_text())
            assert digest(path)==old['sha'] and digest(spec)==old['protocol'] and old['steps']==steps
            return serialization.from_bytes(params,path.read_bytes())
        assert not cpu_eval, 'Policy checkpoint required for CPU evaluation'
        start=time.monotonic()
        tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
        @jax.jit
        def block(params,state,start_idx,archive):
            def step(carry,i):
                w,st=carry
                latent_key=key(s,i+30000)
                v,g=jax.value_and_grad(loss)(w,batch(key(s,i),archive) if archive is not None else batch(key(s,i)),latent_key)
                u,st=tx.update(g,st,w)
                return (optax.apply_updates(w,u),st),v
            return jax.lax.scan(step,(params,state),start_idx+j.arange(100))
        state=tx.init(params)
        logs=[]
        for i in range(0,steps,100):
            (params,state),v=block(params,state,j.int32(i),getattr(game,"archive",None))
            values=np.asarray(v)
            assert np.isfinite(values).all(),(kind,i)
            row={'train/updates':i+100,'train/loss':float(values.mean()),'train/seconds':time.monotonic()-start}
            logs.append(row)
            if not i or (i+100)%500==0:note(e,s,kind,row)
            if any((root/f).exists() for root in (ROOT,ROOT.parent,ROOT.parents[2]) for f in ('STOP','PAUSE')):raise SystemExit(8)
        for part,fn in getattr(game,'validation',{'new_prefix':batch}).items():
            archive=getattr(game,"archive",None)
            val=jax.jit(lambda w,r,ar:validate(w,fn(r,ar) if ar is not None else fn(r),jax.random.fold_in(r,97)))
            vals=[val(params,key(s,i+88000),archive) for i in range(8)]
            for field in vals[0]:
                logs[-1]['validation/'+part+'_'+field]=float(np.mean([v[field] for v in vals]))
        tmp=path.with_suffix('.tmp')
        tmp.write_bytes(serialization.to_bytes(params));tmp.replace(path)
        write(meta,sha=digest(path),steps=steps,protocol=digest(spec),logs=logs)
        note('trained',kind,logs[-1])
        return params
    for method in subset:
        assert method in methods(e)
        if all(raw(e,s,method,sp).exists() for sp in ('ID','OOD')):continue
        kind=estimator(method)
        num=8 if method.endswith('8') else 1
        if kind:
            mdl=Model(kind,d)
            w=mdl.init(key(s,10000),x,mask,y,key(s,10001))
            def objective(w,b,r):
                return mdl.apply(w,b[0],b[1],b[3],r)
            def quality(w,b,r):
                metrics={'loss':objective(w,b,r)}
                if kind!='VAE':
                    z=mdl.apply(w,b[0],b[1],r,8,method=mdl.draw)
                    err=j.linalg.norm(z-b[3][:,None],axis=-1)
                    metrics.update(best_distance=err.min(-1).mean(),mean_distance=err.mean())
                return metrics
            enc=fit(kind,w,objective,2000,quality)
        else:enc={}
        def belief(enc,x,mask,r):
            if kind:return mdl.apply(enc,x,mask,r,num,method=mdl.draw)
            if method=='Exact8':return game.exact(x,mask,r)
            return j.zeros((len(x),0,d))
        actor=Student(a,continuous)
        z=belief(enc,x,mask,key(s,1234))
        init=actor.init(key(s,20000),x,mask,q,z)
        def distill(w,b,r):
            hist,valid,query,_,target=b
            z=belief(enc,hist,valid,r)
            out=actor.apply(w,hist,valid,query,z)
            return policy_loss(out,target,continuous)
        weights=fit(method,init,distill,4000,lambda w,b,r:{'action':distill(w,b,r)})
        def act(params,x,mask,q,r):
            w,est=params
            rk,ak=jax.random.split(r)
            logits=actor.apply(w,x,mask,q,belief(est,x,mask,rk))
            if continuous:return logits
            return jax.random.categorical(ak,logits)
        act.params=(weights,enc)
        def save(sp,**data):
            assert data['reward'].shape==(n,k) and np.isfinite(data['reward']).all()
            write(raw(e,s,method,sp),seed=s,method=method,split=sp,eval_seed=es(e),
                  policy_sha=digest(folder/(method+'.msgpack')),protocol=digest(spec),**data)
            note(e,s,method,sp,'return',data['reward'].sum(1).mean())
        if e!='E61' or cpu_eval:game.evaluate(act,save)
        jax.clear_caches()
if __name__=='__main__':main(sys.argv[2],int(sys.argv[1]),sys.argv[3:] or methods(sys.argv[2]))
