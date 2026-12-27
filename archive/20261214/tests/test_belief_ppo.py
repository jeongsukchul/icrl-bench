"""Numerical tests for full-trial credit and explicit posterior augmentation."""
import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.learners.ppo import belief_ppo as ppo
from icrl_bench.context.estimators import belief_flow as flow


def test_full_trial_gae_crosses_inner_episode_reset():
    reward=jnp.array([[0.,0.,1.,0.,2.]])
    value=jnp.zeros_like(reward)
    valid=jnp.ones_like(reward,dtype=bool)
    outer=jnp.array([[False,False,False,False,True]])
    returns,_=ppo.full_trial_gae(reward,value,valid,outer,1.)
    np.testing.assert_array_equal(returns,[[3.,3.,3.,2.,2.]])


def test_vector_cost_credit_and_padding():
    cost=jnp.array([[[1.,0.],[0.,0.],[0.,2.],[0.,0.],[0.,3.],[0.,0.]]])
    valid=jnp.array([[True,True,True,True,True,False]])
    outer=jnp.array([[False,False,False,False,True,False]])
    returns,_=ppo.full_trial_gae(cost,jnp.zeros_like(cost),valid,outer,1.)
    np.testing.assert_array_equal(returns,[[[1.,5.],[0.,5.],[0.,5.],[0.,3.],[0.,3.],[0.,0.]]])
    np.testing.assert_array_equal(returns@jnp.array([2.,4.]),[[22.,20.,20.,12.,12.,0.]])


def test_gaussian_kl_matches_closed_form():
    old_mean=jnp.zeros((2,2));old_logstd=jnp.zeros_like(old_mean)
    same=ppo.exact_gaussian_kl(old_mean,old_logstd,old_mean,old_logstd)
    different=ppo.exact_gaussian_kl(old_mean,old_logstd,jnp.ones_like(old_mean),old_logstd)
    np.testing.assert_allclose(same,0.)
    np.testing.assert_allclose(different,1.)


def test_belief_pool_initially_preserves_policy_latent():
    model=flow.attach({"params":{}},{},jax.random.PRNGKey(3))
    z=jax.random.uniform(jax.random.PRNGKey(4),(3,32))
    particles=jax.random.normal(jax.random.PRNGKey(5),(3,8,32))
    np.testing.assert_array_equal(flow.pool_features(model,z,particles),z)
