from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.ppo import native_posterior_ppo as student
from icrl_bench.rl.networks import normal_tanh_log_prob


def test_initialization_and_learning():
    k=jax.random.PRNGKey(4)
    settings=teacher.Settings(latent_dim=8,width=32,gamma=1.,gae_lambda=1.,cost_gae_lambda=1.)
    tp=teacher.initialize(k,settings)
    original=jax.tree.map(lambda a:np.array(a,copy=True),tp)
    params=student.initialize_from_teacher(tp)
    T,B,D=8,2,settings.code_size
    p=jax.random.normal(k,(T,B,teacher.PUBLIC_SIZE))
    z=jax.random.normal(k,(T,B,D))
    public=jnp.concatenate((p,jax.random.normal(k,(T,B,student.META_SIZE))),-1)
    m0,s0=teacher.action_from_code(tp,p,z,settings)
    vr0,vc0=teacher.values_from_code(tp,p,z,settings)
    mean,ls,vr,vc=student.forward(params,public,z,settings)
    for a,b in ((m0,mean),(jnp.broadcast_to(s0,m0.shape),ls),(vr0,vr),(vc0,vc)):
        np.testing.assert_allclose(a,b,atol=2e-6,rtol=2e-6)
    for a,b in zip(jax.tree.leaves(original),jax.tree.leaves(tp),strict=True):
        np.testing.assert_array_equal(a,b)
    raw=mean+jnp.exp(ls)*jax.random.normal(k,mean.shape)
    lp=normal_tanh_log_prob(mean,ls,raw)
    valid=jnp.ones((T,B),bool).at[6:,1].set(False)
    done=jnp.zeros_like(valid).at[-1,0].set(True).at[5,1].set(True)
    reward=jnp.zeros((T,B)).at[2].set(1.).at[5].set(1.).at[7,0].set(1.)
    cost=jnp.zeros_like(reward).at[3].set(1.)
    batch=teacher.Rollout(public,z,raw,lp,mean,ls,vr,vc,reward,cost,valid,done)
    targets=student.make_targets(settings)(batch)
    # With lambda=1 and gamma=1 the first state's meta return includes
    # successes beyond inner-episode boundaries, only outer termination.
    np.testing.assert_allclose(targets.reward_target[0],[3.,2.],atol=1e-5)
    np.testing.assert_allclose(targets.cost_target[0],[1.,1.],atol=1e-5)
    audit=student.make_audit(settings)
    np.testing.assert_allclose(audit(params,batch),[0.,0.],atol=1e-5)
    flat=lambda a:jax.tree.map(lambda x:x.reshape((-1,*x.shape[2:])),a)
    ids=jnp.arange(T*B).reshape(2,8)
    mask=valid.reshape(2,8)
    opt=student.make_optimizer(params,1e-4,3e-4)
    state=opt.init(params)
    ep=student.make_epoch(settings,opt)
    warm,state,info=ep(params,state,flat(batch),flat(targets),ids,mask,1.,True)
    assert np.isfinite(info).all()
    for a,b in zip(jax.tree.leaves(params["actor"]),jax.tree.leaves(warm["actor"]),strict=True):
        np.testing.assert_array_equal(a,b)
    new,state,info=ep(warm,state,flat(batch),flat(targets),ids,mask,1.,False)
    assert np.isfinite(info).all()
    assert any(not np.array_equal(a,b) for a,b in zip(jax.tree.leaves(warm["actor"]),jax.tree.leaves(new["actor"]),strict=True))


def test_capped_rollout_bootstraps_without_padding_residual():
    settings = teacher.Settings(gae_lambda=1., cost_gae_lambda=1.)
    valid = jnp.array([[True], [True], [False]])
    ended = jnp.zeros_like(valid)
    reward = jnp.array([[1.], [2.], [0.]])
    cost = jnp.array([[0.], [1.], [0.]])
    values = jnp.array([[2.], [3.], [5.]])
    batch = teacher.Rollout(None, None, None, None, None, None, values, values, reward, cost, valid, ended)
    targets = student.make_targets(settings)(batch)
    np.testing.assert_allclose(targets.reward_target[:, 0], [8., 7., 0.])
    np.testing.assert_allclose(targets.cost_target[:, 0], [6., 6., 0.])


if __name__=="__main__":
    test_initialization_and_learning()
    test_capped_rollout_bootstraps_without_padding_residual()
    print("Posterior PPO initial actor/value parity, outer-return GAE, likelihood, critic-only warmup and update: PASS")
