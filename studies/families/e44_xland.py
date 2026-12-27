from e44_finite import R,dump,BASE
import sys
sys.path[:0]=[str(R/'vendor'),str(R.parents[1]/'build/icrl-first-wheel-lib')]
import numpy as np, jax, jax.numpy as j
from icrl_bench.pipelines.xland import encode,current,ActorCritic
from icrl_bench.envs.xland import data,ENV
from icrl_bench.imitation.xland_posterior import History,draw,init
import xminigrid as x
from flax.serialization import msgpack_restore,from_bytes
from pathlib import Path
import json,hashlib
root=R.parent/'xland_z64'
env,p=x.make(ENV)
rs=data(root,'valid')
@jax.jit
def start(rs,keys):
    def one(r,k):return env.reset(p.replace(ruleset=r),k).observation
    return jax.vmap(one)(rs,keys)
@jax.jit
def policy(ctrl,obs,z):
    return jax.nn.softmax(jax.vmap(lambda a:ActorCritic(64).apply({'params':ctrl},obs,a,None)[0],1,1)(z))
for s in (42,43,44):
    d=R.parent/f'xland_posterior/{s}'
    with np.load(d/'valid-00000.npz') as f:
        tokens,valid,target,ids=[f[k] for k in ('tokens','mask','target','index')]
    weights=(root/f'teacher/{s}/policy-920.msgpack').read_bytes()
    teacher=msgpack_restore(weights)['params']
    key=np.random.default_rng([s,0,20261215,1]).integers(2**32,size=(len(ids),20,2,2),dtype=np.uint32)
    worlds=jax.tree.map(lambda t:t[ids],rs)
    np.testing.assert_allclose(encode(teacher,worlds),target,atol=2e-5)
    obs=start(worlds,key[:,0,0])
    np.testing.assert_allclose(jax.vmap(current)(obs,worlds.goal,j.zeros(len(ids),'i4')),tokens[:,0,369:],atol=.001)
    pos=np.array([0,27,57])
    assert valid[:,pos].all()
    act=lambda z:policy(teacher['actor_critic'],obs,z)
    out=dict(index=ids,true=target,pos=pos,oracle=act(target[:,None]),swap=act(np.roll(target,1,0)[:,None]))
    for m in ('fm','gaussian'):
        assert json.loads((d/m/'config.json').read_text())['teacher']==hashlib.sha256(weights).hexdigest()
        dummy=init(jax.random.PRNGKey(s),m,j.asarray(tokens[:1],float),valid[:1])
        par,mu,sd=from_bytes((dummy,j.zeros(64),j.ones(64)),(d/m/'model.msgpack').read_bytes())
        h=History().apply(par[0],j.asarray(tokens,float),valid)[:,pos]
        sample=jax.jit(lambda h,k:j.clip(mu+sd*draw(par[1],m,h,k),-1,1))
        y=np.stack([sample(h,k) for k in jax.random.split(jax.random.PRNGKey(BASE+s),64)],axis=2)
        out[m]=y
        out[m+'_a']=np.asarray(act(y[:,0]))
    dump('XLand',s,**out)
