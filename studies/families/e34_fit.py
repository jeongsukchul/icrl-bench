"""Matched, frozen-feature fine-tuning of actual map generators for E34."""
import sys,copy
import numpy as np
import jax
import jax.numpy as j
import optax
from flax.serialization import to_bytes
from common import ROOT,note,write
from e34_data import PREV,D,ES,GRID,SPLITS,MODELS,NAMES,SEEDS
from icrl_bench.artifacts import restored,sha,durable_bytes
from icrl_bench.context.estimators import native_direct_z as dz

def expanded(head):
    new=copy.deepcopy(head)
    dense=new['params']['PointHead_0']['Dense_0']
    dense['kernel']=j.pad(dense['kernel'],((0,121),(0,0)))
    return new

def load(sp,features,tag):
    with np.load(D/(sp+'.npz')) as r:
        h=features[sp+'_'+tag+'_h']
        base=np.concatenate([h,r['e']],axis=-1)
        n=len(h)
        hit=r['hit_xy']
        prefix=np.vstack([np.zeros((1,2)),np.cumsum(hit,0,dtype='d')])
        ptr=r['ptr'][:-1,None]
        count=r['end']-ptr
        mean=(prefix[r['end']]-prefix[ptr])/np.maximum(1,count[:,:,None])
        centroid=np.exp(-np.square(mean[:,:,None]-GRID).sum(-1)/(2*.15**2))*(count[:,:,None]>0)
        out=dict(base=base,mem=r['mem'],centroid=centroid.astype('f'),truth=r['layout'].reshape(n,18)/1.5)
        if sp in SPLITS[:3]:
            for key in ('counts','pool','loc'):out[key]=r[key]
        assert base.shape==(n,20,72)
        np.testing.assert_array_equal(out['mem'][:,0],0.)
        return out

def cond(base,m,c):
    z=j.zeros_like(m)
    return j.concatenate([j.broadcast_to(base,(5,*base.shape)),j.stack([z,z,m,m,c])],-1)

def build(model,method):
    opt=dz.optimizer(3e-4)
    mu,sigma=[model['stats'][k] for k in ('z_mean','z_std')]
    def generate(head,c,u):
        z=dz.samples({'head':head},method,c,u,16)
        return 1.5*j.clip(mu+sigma*z,-1.,1.)
    def objective(head,c,coef,target,xy,weight,noise,t,u):
        if method=='fm':
            v=dz.Velocity(18).apply(head,(1-t)*noise+t*target,t,c)
            orig=j.mean(j.square(v-(target-noise)))
        else:
            m,std=dz.GaussianHead(18).apply(head,c)
            orig=dz.gaussian_nll(target,m,std).mean()
        hazard=generate(head,c,u)[:,:,2:].reshape(len(c),8,8,2)
        d2=j.square(xy[:,:,None,:,None,:]-hazard[:,None,:,None,:,:]).sum(-1).min(-1)
        prob=jax.nn.sigmoid((.20-j.sqrt(d2+1e-8))/.04).mean(2)
        correct=j.stack([prob[:,0],1.-prob[:,1]],1)
        bce=-j.log(1e-6+(1-2e-6)*correct).mean(-1)
        align=(bce*weight).sum()/j.maximum(1,weight.sum())
        return orig+coef*align,j.stack([orig,align])
    def batch(p,d,key,size):
        ka,kb,kc,kn,kt,ku=jax.random.split(key,6)
        lane=jax.random.randint(ka,(size,),0,len(d['base']))
        k=jax.random.randint(kb,(size,),0,20)
        c=cond(*(d[field][lane,k] for field in ('base','mem','centroid')))
        counts=d['counts'][lane,k]
        ranks=(jax.random.uniform(kc,(size,2,8))*counts[:,:,None]).astype(j.int32)
        t=d['pool'][lane[:,None,None],j.arange(2)[None,:,None],ranks]
        xy=d['loc'][lane[:,None,None],t]
        target=(d['truth'][lane]-mu)/sigma
        return (p,c,j.array([0.,.5,0.,.5,0.]),target,xy,(counts>0).astype(j.float32),
                jax.random.normal(kn,target.shape),jax.random.uniform(kt,(size,1)),
                jax.random.normal(ku,(size,8,18)))
    axes=(0,0,0,None,None,None,None,None,None)
    loss_grad=jax.vmap(jax.value_and_grad(objective,has_aux=True),in_axes=axes)
    @jax.jit
    def block(p,os,d,keys):
        def step(carry,key):
            p,os=carry
            ((val,metrics),g)=loss_grad(*batch(p,d,key,64))
            delta,os=jax.vmap(opt.update)(g,os,p)
            return (optax.apply_updates(p,delta),os),metrics
        return jax.lax.scan(step,(p,os),keys)
    @jax.jit
    def valid(p,d,keys):
        fn=jax.vmap(objective,in_axes=axes)
        return jax.lax.map(lambda k:fn(*batch(p,d,k,64))[1],keys).mean(0)
    return opt,block,valid,jax.jit(jax.vmap(generate,in_axes=(0,0,None)))

def fit(seed,tag,feats):
    method=MODELS[tag]
    path=ROOT/f'models/E30-{seed}/models/{method}/model.msgpack'
    assert sha(path)==str(feats[tag+'_sha'])
    model=restored(path)
    h0=expanded(model['params']['head'])
    p=jax.tree.map(lambda v:j.stack([v]*5),h0)
    opt,block,valid,draw=build(model,method)
    st=jax.vmap(opt.init)(p)
    data=jax.tree.map(lambda *v:j.asarray(np.concatenate(v,0)),*[load(sp,feats,tag) for sp in SPLITS[:2]])
    validation=jax.tree.map(j.asarray,load('val',feats,tag))
    key=jax.random.fold_in(jax.random.PRNGKey(ES),seed)
    keys=jax.random.split(key,600).reshape(12,50,2)
    vkeys=jax.random.split(jax.random.PRNGKey(ES+5),16)
    train=[];val=[]
    folder=D/f'{seed}-{tag}'
    folder.mkdir(exist_ok=True)
    start=np.asarray(valid(p,validation,vkeys))
    np.testing.assert_allclose(start,np.broadcast_to(start[:1],start.shape),atol=1e-5)
    val.append(start)
    for step,ks in enumerate(keys,1):
        (p,st),out=block(p,st,data,ks)
        train.append(np.array(out))
        val.append(np.asarray(valid(p,validation,vkeys)))
        assert np.isfinite(train[-1]).all() and np.isfinite(val[-1]).all()
        note(seed,tag,step*50,val[-1].round(4).tolist())
        write(folder/'progress.npz',train=np.concatenate(train),val=np.stack(val))
    durable_bytes(folder/'heads.msgpack',to_bytes(jax.device_get(p)))
    note(seed,tag,'saved')
    # Extra inference arms freeze the unmodified head or exchange memory within each pair.
    heads=jax.tree.map(lambda v,ref:j.concatenate([v,ref[None],v[2:3]]),p,h0)
    for stream,sp in enumerate(SPLITS[3:]):
        d=load(sp,feats,tag)
        base,mem,ctr=(d[k] for k in ('base','mem','centroid'))
        z=np.zeros_like(mem)
        m=np.stack([z,z,mem,mem,ctr,z,mem[np.arange(len(mem))^1]])
        conditions=np.concatenate([np.broadcast_to(base,(7,*base.shape)),m],-1)
        noise=np.random.default_rng([ES,100+stream]).standard_normal((128,20,128,18),dtype='f').repeat(2,0)
        dest=folder/f'{sp}.npy'
        buf=np.lib.format.open_memmap(str(dest)+'.tmp',mode='w+',dtype='f',shape=(7,256,20,128,9,2))
        for i in range(0,len(base),4):
            result=np.asarray(draw(heads,conditions[:,i:i+4],noise[i:i+4]))
            assert np.isfinite(result).all()
            buf[:,i:i+4]=result.reshape(7,4,20,128,9,2)
        np.testing.assert_allclose(buf[:,::2,0],buf[:,1::2,0],atol=2e-5)
        buf.flush()
        del buf
        dest.with_suffix('.npy.tmp').replace(dest)
        note(seed,tag,sp,'evaluation draws ready')
if __name__=='__main__':
    seed=int(sys.argv[1])
    assert seed in SEEDS and jax.default_backend()=='gpu'
    with np.load(PREV/f'features-{seed}.npz') as feats:
        for tag in ('G','F'):fit(seed,tag,feats)
