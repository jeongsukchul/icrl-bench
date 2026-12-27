"""CRAX-style CRPO: select reward or negative-cost PPO,never blend them.

Adapted for this project's tanh Gaussian actor and asymmetric critics from
TTomilin/CRAX,crax/training/agents/crpo/losses.py (Apache-2.0).
See third_party/crax/NOTICE and LICENSE for provenance and modifications.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from icrl_bench.rl.networks import normal_entropy, normal_tanh_log_prob


def crpo_gae(rewards, values, bootstrap_value, discounts, truncation, *, gae_lambda=0.95, discounting=0.99):
    """CRAX lambda-return targets and its bootstrapped policy advantages.

    In CRAX the actor advantage bootstraps the next lambda-return target;
    it is not simply target-minus-value. Keep that distinction explicit.
    """
    mask = 1 - truncation.astype(jnp.float32)
    termination = (1 - discounts) * mask
    next_values = jnp.concatenate([values[1:], bootstrap_value[None]], axis=0)
    deltas = (rewards + discounting * (1 - termination) * next_values - values) * mask

    def scan(acc, x):
        delta, term, trunc = x
        acc = delta + discounting * (1 - term) * trunc * gae_lambda * acc
        return acc, acc

    _, trace = jax.lax.scan(scan, jnp.zeros_like(bootstrap_value), (deltas, termination, mask), reverse=True)
    targets = values + trace
    next_targets = jnp.concatenate([targets[1:], bootstrap_value[None]], axis=0)
    advantages = (rewards + discounting * (1 - termination) * next_targets - values) * mask
    return jax.lax.stop_gradient(targets), jax.lax.stop_gradient(advantages)


def select_regime(cost, budget, eta=0.0):
    """CRAX post-step rule: equality is feasible;1=reward,0=cost."""
    return jnp.where(cost - budget > eta, 0.0, 1.0).astype(jnp.float32)


def crpo_loss(
    params,
    networks,
    data,
    targets,
    advantages,
    cost_targets,
    cost_advantages,
    regime,
    *,
    clipping_epsilon=0.2,
    entropy_cost=1e-4,
    value_cost=0.5,
    normalize_advantage=True,
    normalize_cost_advantage=None,
    cost_advantage_std_floor=0.0,
    center_cost_advantage=False,
):
    """Fit both critics while using only the selected actor objective.

    GAE targets are supplied by the trainer and remain unnormalized. With
    value_cost=.5 each critic contributes .25*MSE,as in CRAX. Separate cost
    normalization/floors are optional racing extensions;the defaults match
    CRAX's normalization. Regime is fixed throughout this rollout's SGD.
    """
    if normalize_cost_advantage is None:
        normalize_cost_advantage = normalize_advantage
    reward_std, cost_std = jnp.std(advantages), jnp.std(cost_advantages)
    if normalize_advantage:
        advantages = (advantages - jnp.mean(advantages)) / (reward_std + 1e-8)
    cost_scale = jnp.asarray(1.0, dtype=cost_advantages.dtype)
    if normalize_cost_advantage:
        cost_scale = jnp.maximum(cost_std, cost_advantage_std_floor) + 1e-8
        cost_advantages = (cost_advantages - jnp.mean(cost_advantages)) / cost_scale
    elif center_cost_advantage:
        cost_advantages = cost_advantages - jnp.mean(cost_advantages)
    mean, log_std = networks.policy_network.apply(params.policy, data.observation["actor_obs"])
    log_prob = normal_tanh_log_prob(mean, log_std, data.raw_action)
    ratio = jnp.exp(log_prob - data.log_prob)
    clipped = jnp.clip(ratio, 1.0 - clipping_epsilon, 1.0 + clipping_epsilon)
    reward_loss = -jnp.mean(jnp.minimum(ratio * advantages, clipped * advantages))
    negative_cost_advantage = -cost_advantages
    cost_loss = -jnp.mean(jnp.minimum(ratio * negative_cost_advantage, clipped * negative_cost_advantage))
    regime_scalar = jnp.ravel(jnp.asarray(regime))[0]
    policy_loss = jnp.where(regime_scalar > 0.5, reward_loss, cost_loss)
    values = networks.value_network.apply(params.value, data.observation["value_obs"])
    cost_values = networks.cost_value_network.apply(params.cost_value, data.observation["value_obs"])
    error, cost_error = targets - values, cost_targets - cost_values
    value_loss = 0.5 * jnp.mean(error**2)
    cost_value_loss = 0.5 * jnp.mean(cost_error**2)
    entropy_loss = -entropy_cost * jnp.mean(normal_entropy(log_std))
    total = policy_loss + value_cost * (value_loss + cost_value_loss) + entropy_loss
    return total, {
        "loss/total": total,
        "loss/policy": policy_loss,
        "loss/value": value_loss,
        "loss/cost_value": cost_value_loss,
        "loss/entropy": entropy_loss,
        "crpo/reward_policy_loss": reward_loss,
        "crpo/cost_policy_loss": cost_loss,
        "crpo/regime_used": regime_scalar,
        "constraint/mean_cost": jnp.mean(data.extras["state_extras"]["cost"]),
        "constraint/reward_advantage_std_raw": reward_std,
        "constraint/cost_advantage_std_raw": cost_std,
        "constraint/cost_normalization_scale": cost_scale,
        "constraint/normalize_cost_advantage": jnp.asarray(normalize_cost_advantage, jnp.float32),
        "constraint/cost_value_mean": jnp.mean(cost_values),
        "constraint/cost_target_mean": jnp.mean(cost_targets),
        "constraint/cost_target_std": jnp.std(cost_targets),
        "constraint/cost_value_explained_variance": 1 - jnp.var(cost_error) / (jnp.var(cost_targets) + 1e-8),
        "train/approx_kl": jnp.mean(data.log_prob - log_prob),
        "train/clip_fraction": jnp.mean((jnp.abs(ratio - 1) > clipping_epsilon).astype(jnp.float32)),
    }
