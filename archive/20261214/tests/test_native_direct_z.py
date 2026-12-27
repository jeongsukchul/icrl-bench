"""Causality, frozen target identity and cached sampler numerical checks."""
from copy import deepcopy
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.context.estimators import native_direct_z as direct
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net


def small_transformer():
    net.WIDTH,net.HEADS,net.LAYERS=32,4,2
    net.TSTEP_WIDTH,net.FF_WIDTH,net.FF_DROPOUT=32,64,0.


def test_causal_frames():
    rng=np.random.default_rng(4)
    B,T=2,24
    valid=np.ones((B,T),bool)
    budgets=np.array([20.,40.],np.float32)
    obs=rng.normal(size=(B,T+1,23)).astype(np.float32)
    token=np.zeros((B,T,52),np.float32)
    remaining=budgets.copy()
    prior=np.zeros((B,5),np.float32)
    age=np.zeros(B,np.int32);episode=age.copy()
    frames=[]
    for t in range(T):
        frames.append(direct.frame(obs[:,t],remaining,budgets,age,episode,prior))
        token[:,t,:23]=obs[:,t];token[:,t,23]=remaining
        token[:,t,24:26]=rng.uniform(-1,1,(B,2))
        token[:,t,26]=(t==9)
        token[:,t,27]=rng.integers(0,6,B)
        token[:,t,28:51]=obs[:,t+1]
        token[:,t,51]=(t%6==5)
        ended=token[:,t,51].astype(bool)
        remaining=np.where(ended,budgets,remaining-token[:,t,27])
        prior=token[:,t,24:28]
        prior=np.concatenate((prior,ended[:,None]),-1)
        age=np.where(ended,0,age+1);episode+=ended
    x,ep,seen=direct.archive_frames(token,valid,budgets,require_complete=False)
    np.testing.assert_allclose(x,np.stack(frames,axis=1),atol=0,rtol=0)
    assert not seen[0,9] and seen[0,10]
    assert ep[0,5]==0 and ep[0,6]==1
    aug,_,_=direct.archive_frames(token,valid,budgets,require_complete=False,evidence=True)
    memory=direct.EventMemory(B)
    online=np.stack([memory.append(x[:,i],valid[:,i]) for i in range(T)],axis=1)
    np.testing.assert_allclose(aug,online,rtol=1e-6,atol=1e-6)
    np.testing.assert_array_equal(aug[:,:10,32:36],np.zeros((B,10,4),np.float32))
    assert (aug[:,10,32]==1.).all()
    changed=token.copy();changed[:,10:,24:26]*=-1
    xx,_,_=direct.archive_frames(changed,valid,budgets,require_complete=False)
    np.testing.assert_array_equal(x[:,:11],xx[:,:11])


def test_sampler_and_cache():
    small_transformer()
    rng=jax.random.PRNGKey(7)
    B,T,D=2,32,8
    x=jax.random.normal(rng,(B,T,direct.FRAME_SIZE))
    norm=dict(mu=jnp.zeros(direct.FRAME_SIZE),nu=jnp.ones(direct.FRAME_SIZE))
    p,s=direct.initialize(rng,D,"nominal")
    fp,fs=direct.initialize(rng,D,"fm")
    gp,gs=direct.initialize(rng,D,"gaussian")
    for candidate in (fp,gp):
        for a,b in zip(jax.tree.leaves(p["encoder"]),jax.tree.leaves(candidate["encoder"]),strict=True):
            np.testing.assert_array_equal(a,b)
    enc=jax.jit(net.sequence)(p["encoder"],s,norm,x)
    changed=x.at[:,16:].add(99.)
    other=jax.jit(net.sequence)(p["encoder"],s,norm,changed)
    np.testing.assert_allclose(enc[:,:16],other[:,:16],rtol=1e-6,atol=1e-6)
    cache=net.init_cache(B,T)
    step=jax.jit(net.cached_sequence)
    for i in range(T):
        h,cache=step(p["encoder"],s,norm,x[:,i],cache,jnp.int32(i))
        np.testing.assert_allclose(h,enc[:,i],rtol=2e-5,atol=2e-5)
    settings=teacher.Settings(latent_dim=D,width=32)
    tp=teacher.initialize(rng,settings)
    c=jax.random.normal(rng,(B,teacher.CONTEXT_SIZE))
    z=teacher.encode_context(tp,c,settings)
    stats=dict(norm=norm,z_mean=jnp.zeros(D),z_std=jnp.ones(D))
    indices=jnp.broadcast_to(jnp.arange(0,T,4)[None],(B,8))
    noise=jax.random.normal(rng,(B,8,4,D))
    h=enc[:,0]
    m,std=direct.GaussianHead(D).apply(gp["head"],h)
    eps=jax.random.normal(rng,(B,4096,D))
    draws=direct.samples(gp,"gaussian",h,eps,16)
    np.testing.assert_allclose(draws,m[:,None]+std[:,None]*eps,atol=1e-6)
    assert np.min(std)>=direct.GAUSSIAN_STD_FLOOR
    assert np.isfinite(direct.gaussian_nll(z,m,std)).all()
    for method,params,spectral in [("nominal",p,s),("fm",fp,fs),("gaussian",gp,gs)]:
        opt=direct.optimizer(3e-4)
        upd=direct.make_update(method,opt)
        new,st,ss,loss,grad=upd(params,opt.init(params),spectral,norm,x,jnp.ones((B,T),bool),z,rng)
        assert np.isfinite(float(loss)+float(grad))
        model=dict(params=new,spectral=ss,stats=stats,prior=z)
        f=direct.make_diagnostic(method,4,4,settings)
        metrics=f(model,tp,x,indices,z,noise)
        assert all(np.isfinite(v).all() for v in metrics.values())
        act=direct.make_actor(method,4,settings)
        a,zz,clip,cache=act(model,tp,x[:,0],jnp.zeros((B,D)),net.init_cache(B,T),np.int32(0),
                            rng,rng,jnp.ones(B,bool))
        assert a.shape==(B,2) and np.isfinite(a).all() and np.max(np.abs(zz))<=1.


if __name__=="__main__":
    test_causal_frames()
    test_sampler_and_cache()
    print("direct-z causal frame, cache, common initialization, loss and frozen-policy diagnostic checks: PASS")
