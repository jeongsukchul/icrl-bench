"""Supervised direct-z task posterior and permutation-invariant policy feature.

The task codec and conditional flow are frozen during PPO. A separate frozen
causal history encoder conditions the flow, while the ordinary actor encoder
remains trainable. The set feature starts at zero, preserving the BC actor.
"""
import jax
import jax.numpy as jnp
from flax import linen as nn

from icrl_bench.pipelines.dark_learning import MLP

TASK_SIZE=20
CODE_SIZE=32
HISTORY_SIZE=64


class TaskEncoder(nn.Module):
    @nn.compact
    def __call__(self,context):
        return jnp.tanh(MLP(CODE_SIZE,(64,64))(context))


class Velocity(nn.Module):
    @nn.compact
    def __call__(self,z,time,history):
        time=jnp.broadcast_to(time,(*z.shape[:-1],1))
        temporal=jnp.concatenate((time,jnp.sin(jnp.pi*time),jnp.cos(jnp.pi*time)),axis=-1)
        return MLP(CODE_SIZE,(128,128,128))(jnp.concatenate((z,temporal,history),axis=-1))


class BeliefPool(nn.Module):
    @nn.compact
    def __call__(self,particles):
        x=nn.elu(nn.Dense(64)(particles))
        x=nn.elu(nn.Dense(32)(x))
        pooled=jnp.concatenate((x.mean(axis=-2),x.max(axis=-2)),axis=-1)
        pooled=nn.elu(nn.Dense(64)(pooled))
        return nn.Dense(CODE_SIZE,kernel_init=nn.initializers.zeros,bias_init=nn.initializers.zeros)(pooled)


def flow_loss(params,history,target,key):
    a,b=jax.random.split(key)
    noise=jax.random.normal(a,target.shape,dtype=target.dtype)
    time=jax.random.uniform(b,(*target.shape[:-1],1),dtype=target.dtype)
    halfway=(1-time)*noise+time*target
    velocity=Velocity().apply(params,halfway,time,history)
    return jnp.square(velocity-(target-noise)).mean()


def sample_normalized(params,condition,noise,steps):
    """Deterministic Euler propagation of a fixed Gaussian sample set."""
    # condition: [..., H], noise: [N, D] (same base particles for every history).
    z=jnp.broadcast_to(noise,(*condition.shape[:-1],*noise.shape))
    context=jnp.broadcast_to(condition[...,None,:],(*z.shape[:-1],condition.shape[-1]))
    def step(i,x):
        time=jnp.full((*x.shape[:-1],1),i/steps,jnp.float32)
        return x+Velocity().apply(params,x,time,context)/steps
    return jax.lax.fori_loop(0,steps,step,z)


def particles(posterior,history,steps=16):
    normalized=(history-posterior["history_mean"])/posterior["history_std"]
    return sample_normalized(posterior["flow"],normalized,posterior["noise"],steps)


def pool_features(model,z,particle_set):
    return z+BeliefPool().apply(model["params"]["belief_pool"],jax.lax.stop_gradient(particle_set))


def attach(model,posterior,key):
    params=dict(model["params"],belief_pool=BeliefPool().init(key,jnp.zeros((8,CODE_SIZE))))
    return dict(model,params=params,posterior=posterior)
