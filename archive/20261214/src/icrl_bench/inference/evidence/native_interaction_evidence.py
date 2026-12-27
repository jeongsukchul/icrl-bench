"""Auxiliary observation likelihood, not a reward/cost value function.

Predict a contact event at an observed public position given a frozen z.
The training target is the empirical frequency of actual simulator contacts
at visited cells, not a hidden hazard label or future expected return.
"""
import jax
import jax.numpy as jnp
from flax import linen as nn


class ContactLikelihood(nn.Module):
    conditioned: bool=True

    @nn.compact
    def __call__(self,z,xy):
        x=jnp.concatenate((z,xy),-1) if self.conditioned else xy
        for _ in range(3):
            x=nn.silu(nn.Dense(128)(x))
        return nn.Dense(1)(x)[...,0]


def nll(logit,target):
    return jax.nn.softplus(logit)-target*logit
