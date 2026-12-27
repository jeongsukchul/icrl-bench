"""Context-conditioned Qs and optional cross-context training augmentation."""

import copy
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

import icrl_bench.rma.models as shared
from icrl_bench.rma.adapter import make_adapter

V_FEATURES = shared.CURRENT + shared.LATENT + shared.HISTORY * shared.PAIR
Q_FEATURES = V_FEATURES + 2


@lru_cache(maxsize=8)
def gaussian_quadrature(order=3):
    """Tensor Gauss-Hermite integration of independent standard Normals."""
    if order < 2:
        raise ValueError("At least two quadrature points per action coordinate")
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    x, y = np.meshgrid(nodes * np.sqrt(2.0), nodes * np.sqrt(2.0), indexing="ij")
    wx, wy = np.meshgrid(weights / np.sqrt(np.pi), weights / np.sqrt(np.pi), indexing="ij")
    return np.stack([x.ravel(), y.ravel()], -1).astype(np.float32), (wx * wy).ravel().astype(np.float32)


def encode_context(policy, params, factors):
    if hasattr(policy, "critic_context"):
        return policy.critic_context(params, factors)
    return policy.apply(params, factors, method=policy.encode)


def critic_features(params, networks, observation, action=None):
    current = observation["actor_obs"][..., : shared.CURRENT]
    factors = observation["critic_factors"]
    history = observation["critic_history"]
    if (
        factors.shape[-1] not in shared.PHYSICAL_CONTEXT_DIMENSIONS
        or factors.shape[:-1] != current.shape[:-1]
        or history.shape != current.shape[:-1] + (50, 18)
    ):
        raise ValueError("Expected observable history50x18 and one encoded domain context")
    z = encode_context(networks.policy_network, params.policy, factors)
    fields = [current, z]
    if action is not None:
        if action.shape != current.shape[:-1] + (2,):
            raise ValueError("Normalized steering/speed action2 required")
        fields.append(action)
    fields.append(history.reshape(current.shape[:-1] + (900,)))
    return jnp.concatenate(fields, -1)


def q_value(params, networks, observation, action, cost=False):
    features = critic_features(params, networks, observation, action)
    network = networks.cost_value_network if cost else networks.value_network
    return network.apply(params.cost_value if cost else params.value, features)


def history_value(params, networks, observation, action=None, cost=False):
    features = critic_features(params, networks, observation)
    network = networks.cost_value_network if cost else networks.value_network
    return network.apply(params.cost_value if cost else params.value, features)


def v_baseline(params, networks, observation, cost=False):
    # Shared PPO passes cost as its fourth POSITIONAL argument. Keep this
    # distinct from the common Q/V training prediction's fourth action input.
    return history_value(params, networks, observation, cost=cost)


def q_baseline(params, networks, observation, cost=False, *, order=3):
    """Action-independent V_Q; does not use the actual sampled rollout action.

    Integrates the ACTUAL conditional behavior policy, including any recorded
    context proposal. Scan avoids materializing nine copies of a long rollout's
    hidden activations. There is no learned V head or target-network ensemble.
    """
    mean, log_std = networks.policy_network.apply(params.policy, observation["actor_obs"])
    nodes, weights = gaussian_quadrature(order)

    def add(total, point):
        noise, weight = point
        action = jnp.tanh(mean + jnp.exp(log_std) * noise)
        return total + weight * q_value(params, networks, observation, action, cost), None

    return jax.lax.scan(
        add, jnp.zeros(mean.shape[:-1], mean.dtype), (jnp.asarray(nodes), jnp.asarray(weights))
    )[0]


def pad_context_values(value_params, *, action_q):
    """Embed a current98+context8 V exactly, initially ignoring action/history."""
    p = copy.deepcopy(value_params)
    kernel = p["params"]["Dense_0"]["kernel"]
    if kernel.shape[0] != 106:
        raise ValueError("Warm start requires the existing106D context V")
    width = Q_FEATURES if action_q else V_FEATURES
    p["params"]["Dense_0"]["kernel"] = jnp.concatenate(
        [jnp.asarray(kernel), jnp.zeros((width - 106, kernel.shape[1]), kernel.dtype)], 0
    )
    return jax.tree_util.tree_map(jnp.asarray, p)


class CrossContextEnv:
    """One-step context proposals; no commitment/hold timer or state reset.

    Physical GMMVI draws remain unchanged. Teacher actions may use an independent
    q-bank context. Critic receives one context encoding the actual simulated
    domain, never raw privileged pose. Student actor inputs contain NO true
    factors: only observable history and exogenous context proposals.
    """

    def __init__(
        self, base, normalized_bank=None, *, cross_probability=0.1, actor_history_length=shared.HISTORY
    ):
        if not 0 <= cross_probability <= 1:
            raise ValueError("Context exploration probability must lie in[0,1]")
        self.base, self.bank = base, None if normalized_bank is None else jnp.asarray(normalized_bank)
        self.cross_probability = float(cross_probability)
        if base.mode == "student" and base.physical_context and self.cross_probability:
            raise ValueError(
                "Student vehicle context exploration needs joint physical proposals; set cross_probability=0"
            )
        if self.bank is not None and (self.bank.ndim != 2 or self.bank.shape[1] != 8):
            raise ValueError("Normalized joint domain bank[K,8] required")
        self.actor_history_length = shared.validate_history_length(actor_history_length)
        if base.mode == "student" and self.actor_history_length > base.history_length:
            raise ValueError("Student actor window must fit the environment history buffer")
        self.actor_observation_size = (
            base.actor_observation_size
            if base.mode == "teacher"
            else shared.CURRENT + self.actor_history_length * shared.PAIR + 9
        )
        self.observation_size = self.actor_observation_size

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _observation(self, state, key=None, previous=None):
        factors = self.base.context_factors(state)
        dr = factors[..., :8]
        if key is not None:
            k1, k2 = jax.random.split(jax.random.fold_in(key, 903110))
            cross = jax.random.bernoulli(k1, self.cross_probability, dr.shape[:-1])
            proposed = (
                jax.random.uniform(k2, dr.shape, minval=-1.0, maxval=1.0)
                if self.bank is None
                else self.bank[jax.random.randint(k2, dr.shape[:-1], 0, len(self.bank))]
            )
        elif previous is not None:
            cross, proposed = previous["cross_context"], previous["execution_factors"]
        else:
            raise ValueError("A reset/step key or previous proposal is required")
        obs = dict(
            state.obs,
            critic_factors=factors,
            critic_history=state.adaptation_history,
            cross_context=cross,
            execution_factors=proposed,
        )
        if self.mode == "teacher":
            obs["actor_obs"] = jnp.concatenate(
                [
                    state.obs["actor_obs"][..., :98],
                    jnp.where(cross[..., None], proposed, dr),
                    factors[..., 8:],
                ],
                -1,
            )
        else:
            # Only independent proposal factors enter Student observations.
            history = state.adaptation_history[..., -self.actor_history_length :, :]
            history = history.reshape(dr.shape[:-1] + (self.actor_history_length * shared.PAIR,))
            obs["actor_obs"] = jnp.concatenate(
                [
                    state.obs["actor_obs"][..., : shared.CURRENT],
                    history,
                    proposed,
                    cross[..., None].astype(jnp.float32),
                ],
                -1,
            )
        return state._replace(obs=obs)

    def reset(self, key, dynamics_params=None):
        return self._observation(self.base.reset(key, dynamics_params), key)

    def with_dynamics_params(self, state, dynamics_params):
        return self._observation(self.base.with_dynamics_params(state, dynamics_params), previous=state.obs)

    def step(self, state, action, key=None):
        if key is None:
            raise ValueError("A key is required for per-step context exploration")
        next_state, out = self.base.step(state, action, key)
        return self._observation(next_state, key), out


class StudentContextActor:
    """Frozen Teacher motor and encoder with a trainable history adapter."""

    def __init__(
        self, teacher, *, history_length=shared.HISTORY, adapter_architecture="mlp", adapter_frame_widths=None
    ):
        self.teacher = teacher
        self.history_length = shared.validate_history_length(history_length)
        self.adapter = make_adapter(
            adapter_architecture,
            history_length=self.history_length,
            simnorm_dim=teacher.simnorm_dim,
            frame_widths=adapter_frame_widths,
        )

    def critic_context(self, params, factors):
        return self.teacher.apply(params["teacher"], factors, method=self.teacher.encode)

    def apply(self, params, observation):
        end = shared.CURRENT + self.history_length * shared.PAIR
        if observation.shape[-1] != end + 9:
            raise ValueError("Student expects current observations, causal history, proposal8 and mask1")
        h = observation[..., shared.CURRENT : end].reshape(
            observation.shape[:-1] + (self.history_length, shared.PAIR)
        )
        inferred = self.adapter.apply(params["adapter"], h)
        # A nominal Student never obtains the true vehicle context. Its
        # joint FM proposals are handled separately by the inference selector.
        if self.teacher.factor_dimension > shared.LATENT:
            z = inferred
        else:
            proposed = self.critic_context(params, observation[..., end : end + 8])
            z = jnp.where(observation[..., end + 8 : end + 9] > 0.5, proposed, inferred)
        return self.teacher.apply(
            params["teacher"], observation[..., :98], z, method=self.teacher.act_with_latent
        )
