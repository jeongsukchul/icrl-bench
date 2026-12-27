"""Policy features for explicit-only inference, shared by rollout and replay."""
import jax.numpy as jnp
from flax import linen as nn


class SetEncoder(nn.Module):
    dim: int

    @nn.compact
    def __call__(self, samples):
        z = samples.reshape(*samples.shape[:-1], -1, self.dim)
        mean = z.mean(-2)
        hidden = nn.elu(nn.Dense(64)(z)).mean(-2)
        correction = nn.Dense(self.dim, kernel_init=nn.initializers.zeros)(hidden)
        return mean + correction


def features(params, public, codes, dim):
    if "belief_pool" in params:
        codes = SetEncoder(dim).apply(params["belief_pool"], codes)
    if codes.shape[-1] != dim:
        raise ValueError("Unexpected explicit code width")
    return jnp.concatenate((public, codes), -1)
