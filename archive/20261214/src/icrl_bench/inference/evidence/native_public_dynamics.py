"""One-step public planar-displacement predictor for evidence evaluation."""
import jax.numpy as jnp
from flax import linen as nn


class Displacement(nn.Module):
    @nn.compact
    def __call__(self,observation,action):
        x=jnp.concatenate((observation,action),-1)
        for _ in range(3):
            x=nn.elu(nn.Dense(128)(x))
        return nn.Dense(2)(x)
