"""Offline code probes. Run each family in a clean process for its original imports."""
import numpy as np, sys, os
from pathlib import Path
import jax, jax.numpy as j
from flax.serialization import msgpack_restore
R=Path(__file__).resolve().parents[2]/'runs/track_a_1215'
OUT=R/'families_1218/raw'
BASE=2026122444
def dump(task,s,**data):
    name=OUT/f'E44-{task}-{s}.npz'
    assert not name.exists()
    with open(str(name)+'.tmp','wb') as f:
        np.savez_compressed(f,**data)
    os.replace(str(name)+'.tmp',name)
    print('saved',name.name,flush=True)

def dark():
    d=R/'dark_transfer_1217'
    sys.path.insert(0,str(d))
    from posterior import (C,K,H,make_home,start_features,build,dataset,load_teacher,
                           settings,action_from_code,condition,decode_from,restored,MASK)
    proto=C.Protocol('darkpoint',K,H)
    raw=dataset()
    # Only the public initial observation. Verify invariance to all four goals.
    obs=start_features(proto)(build(raw,make_home(proto)),j.zeros(320,dtype='i4'))[:,:26]
    p=MASK/MASK.sum(-1,keepdims=True)
    @jax.jit
    def act(ctrl,o,z):
        return j.tanh(action_from_code(ctrl,j.broadcast_to(o[:,None,:],(*z.shape[:-1],26)),z,settings)[0])
    for s in (42,43,44):
        codes=np.load(d/f'reports/codes_{s}.npz')
        np.testing.assert_allclose(codes['goals'],raw[0],atol=1e-6)
        np.testing.assert_allclose(codes['hazards'],raw[1],atol=1e-6)
        z=codes['code']
        ctrl=load_teacher(s)
        net=restored(d/f'out/student{s}/posterior.msgpack')
        rng=np.random.default_rng([BASE,s])
        desc=dict(z=z,p=p,oracle=act(ctrl,obs,z),public=obs,mean_a=act(ctrl,obs,j.asarray(p)@z))
        ix=np.repeat(np.arange(320),15)
        cond=condition(raw[0][ix],raw[1][ix],j.tile(MASK,(320,1)))
        w=rng.standard_normal((len(ix),128,32),dtype='f')
        for m in ('fm','gaussian'):
            def run(net,o,x,n):
                a=decode_from(net,m,x,n)
                return a,act(ctrl,o,a)
            do=jax.jit(run)
            vals=[do(net,obs[ix[i:i+96]],cond[i:i+96],w[i:i+96]) for i in range(0,len(ix),96)]
            desc[m],desc[m+'_a']=[np.concatenate(t) for t in zip(*vals)]
        dump('Corners',s,**desc)

def alchemy():
    d=R/'alchemy_p9_1216'
    sys.path.insert(0,str(d))
    from student import materials,conditioning,samples,read,net
    data=materials()
    z=np.asarray(data['z'])
    allm=np.asarray(data['mask'])
    size=allm.sum(1)
    rg=np.random.default_rng(BASE)
    idx=np.concatenate([rg.permutation(np.flatnonzero(size==k))[:64] for k in np.unique(size)])
    p=allm[idx]/size[idx,None]
    x=conditioning(data)[idx]
    @jax.jit
    def act(ctrl,codes):
        # Same first-episode axis. Each candidate is separately repeated 16 times.
        shape=codes.shape[:-1]
        tile=j.repeat(codes.reshape(-1,1,32),16,axis=1)
        def prob(axis):
            pub=j.tile(j.eye(4)[axis],(len(tile),1))
            logit=net.apply(ctrl,pub,tile,j.ones(tile.shape[:-1],bool))[0]
            return jax.nn.softmax(logit).reshape((*shape,6))
        return jax.vmap(prob)(j.arange(3))
    for s in (42,43,44):
        rng=np.random.default_rng([BASE,s])
        params=read(d/f'out/{s}/est.msgpack')
        ctrl=jax.tree.map(lambda a:a[2],read(d/f'out/{s}/ppo200.msgpack'))
        par=[params[str(i)] for i in range(4)]
        gen=jax.jit(samples)
        parts=[]
        for i in range(0,len(idx),16):
            xx=x[i:i+16]
            w=rng.standard_normal((len(xx),1024,32),dtype='f')
            u=rng.random(w.shape[:2],dtype='f')
            parts.append(np.asarray(gen(par,xx,w,u))[1:3])
        g,f=np.concatenate(parts,axis=1)
        vals=dict(z=z,idx=idx,allm=allm,p=p,oracle=act(ctrl,z),mean_a=act(ctrl,j.array(p@z)))
        # For the deployed set policy, evaluate complete sets and shuffle them across beliefs offline.
        def sets(a):
            token=j.asarray(a.reshape(-1,16,32))
            obs=j.tile(j.eye(4)[0],(len(token),1))
            return jax.nn.softmax(net.apply(ctrl,obs,token,j.ones(token.shape[:2],bool))[0]).reshape(len(idx),-1,6)
        for m,y in [('fm',f),('gaussian',g)]:
            vals[m]=y
            vals[m+'_a']=sets(y[:,:16*8])
        dump('Alchemy',s,**vals)

def regions():
    from e41_models import Estimator,sampler
    from e40 import Policy
    from e40_data import features,posterior
    from e41_data import CODES
    @jax.jit
    def action(params,x,token):
        return jax.vmap(lambda t: Policy().apply(params,x,t),in_axes=1,out_axes=1)(token)
    for prefix,z in CODES.items():
        def pad(v):return np.pad(v,((0,0),(0,0),(0,16-v.shape[-1])))
        for s in (42,43,44):
            d=R/f'families_1218/models/E41/s{s}'
            def load(label):
                return msgpack_restore((d/(prefix+label+'.msgpack')).read_bytes())
            raw=np.load(OUT/f'E41-{s}.npz')
            test=raw['test'][:,-384:].reshape(-1,8)
            assert raw['eval_seed']==2026122441
            rule=np.tile(raw['rule'][-384:],2)
            x=features(test,rule,np.zeros_like(test))
            cond=np.concatenate([x,np.zeros((*x.shape[:2],1),'f')],-1)
            p=posterior(test,rule)
            actor=load('FM')
            vals=dict(z=z,p=p,rule=rule,test=test,oracle=action(actor,x,pad(np.broadcast_to(z,(len(x),*z.shape)))),
                      mean_a=action(actor,x,pad((p@z)[:,None].astype('f'))))
            rng=np.random.default_rng([BASE,s])
            w=rng.standard_normal((len(p),128,z.shape[-1]),dtype='f')
            u=rng.random(w.shape[:2],dtype='f')
            for label in ('FM','Gaussian'):
                model=load(label+'_est')
                sample=sampler(Estimator(z.shape[1],label))
                y=np.concatenate([sample(model,cond[i:i+48],w[i:i+48],u[i:i+48]) for i in range(0,len(p),48)])
                vals[label.lower()]=y
                vals[label.lower()+'_a']=np.concatenate([action(actor,x[i:i+48],pad(y[i:i+48])) for i in range(0,len(p),48)])
            dump('Room'+prefix,s,**vals)

if __name__=='__main__':globals()[sys.argv[1]]()
