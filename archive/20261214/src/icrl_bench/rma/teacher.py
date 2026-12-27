"""PPO-Lag teacher with context-conditioned reward and cost critics."""

import math

import jax
import jax.numpy as jnp

from icrl_bench.rl.losses import ppo_lagrange_loss
from icrl_bench.rl.presets import DefaultPPOTrainer
from icrl_bench.rma.context import read_vehicle_context_normalization, validate_simnorm_dim
from icrl_bench.rma.critics import (
    Q_FEATURES, V_FEATURES, encode_context, history_value, q_baseline, q_value, v_baseline,
)
from icrl_bench.rma.models import CURRENT, LATENT, TeacherPolicy
from icrl_bench.rma.regularization import (
    bounded_gaussian_prior,
    bounded_sigreg_statistic,
    imq_mmd_squared,
    sigreg_statistic,
)
from icrl_bench.rma.response import context_response_loss
from icrl_bench.rma.returns import n_step_returns


def context_value(params, networks, observation, action=None, cost=False):
    z = encode_context(networks.policy_network, params.policy, observation["critic_factors"])
    x = jnp.concatenate([observation["actor_obs"][..., :CURRENT], z], -1)
    network = networks.cost_value_network if cost else networks.value_network
    return network.apply(params.cost_value if cost else params.value, x)


def context_vae_loss(params, policy, factors, key, beta):
    reconstruction, target, mean, log_variance = policy.apply(
        params, factors, key, method=policy.reconstruct_context
    )
    squared_error = jnp.square(reconstruction - target)
    kl_by_coordinate = 0.5 * (jnp.square(mean) + jnp.expm1(log_variance) - log_variance)
    kl = kl_by_coordinate.sum(-1).mean()
    mse = squared_error.mean()
    loss = 0.5 * mse + beta * kl / target.shape[-1]
    metrics = {
        "context/vae_loss": loss,
        "context/vae_reconstruction_MSE": mse,
        "context/vae_DR_MSE": squared_error[..., :8].mean(),
        "context/vae_KL_nats": kl,
        "context/vae_posterior_std": jnp.exp(0.5 * log_variance).mean(),
    }
    if target.shape[-1] > 8:
        metrics["context/vae_vehicle_MSE"] = squared_error[..., 8:].mean()
    return loss, metrics


class RMATeacherTrainer(DefaultPPOTrainer):
    def __init__(
        self,
        env,
        config,
        *,
        critic_mode="action_q",
        n_steps=1024,
        regularizer="none",
        coefficient=0.0,
        vae_beta=1.0,
        response_coefficient=0.0,
        probe_count=256,
        projections=1024,
        prior_std=0.35,
        noise_scale=0.25,
        freeze_log_std=True,
        bounded_context=True,
        vehicle_context_normalization=None,
        simnorm_dim=None,
        **kwargs,
    ):
        if env.mode != "teacher" or not config.use_ppo_lag:
            raise ValueError("RMA teacher requires teacher observations and PPO-Lag")
        if config.end_log_std is not None:
            raise ValueError("Teacher motor noise is explicit; disable the flat-policy log_std schedule")
        if critic_mode not in {"context_v", "history_v", "action_q"} or regularizer not in [
            "none",
            "mmd",
            "sigreg",
            "bounded_sigreg",
            "beta_vae",
        ]:
            raise ValueError("Unknown critic or regularizer")
        if coefficient < 0 or response_coefficient < 0 or noise_scale <= 0 or prior_std <= 0:
            raise ValueError("Invalid regularizer or policy scale")
        if not math.isfinite(vae_beta) or vae_beta < 0:
            raise ValueError("vae_beta must be finite and nonnegative")
        if response_coefficient and not env.physical_context:
            raise ValueError("Context response learning requires vehicle fields")
        normalization = read_vehicle_context_normalization(vehicle_context_normalization)
        if normalization is not None and len(normalization.mean) != env.factor_dimension - LATENT:
            raise ValueError("Vehicle context normalization must match the configured vehicle fields")
        if regularizer == "sigreg" and bounded_context:
            raise ValueError("Unbounded Gaussian SIGReg requires a linear context output")
        self.critic_mode, self.n_steps = critic_mode, n_steps
        self.regularizer, self.coefficient = regularizer, coefficient
        self.vae_beta = vae_beta
        self.response_coefficient = response_coefficient
        self.min_slip_speed = 0.5 / float(env.domain_spec.nominal_params.v_max)
        self.probe_count, self.projections, self.prior_std = probe_count, projections, prior_std
        super().__init__(env, config, **kwargs)
        self.networks = self.networks._replace(
            policy_network=TeacherPolicy(
                hidden=tuple(config.policy_hidden_layer_sizes),
                log_std=config.init_log_std,
                layer_norm=config.policy_use_layer_norm,
                output_scale=config.policy_output_init_scale,
                noise_scale=noise_scale,
                freeze_log_std=freeze_log_std,
                bounded_context=bounded_context,
                factor_dimension=env.factor_dimension,
                context_response=response_coefficient > 0.0,
                vehicle_context_normalization=normalization,
                simnorm_dim=validate_simnorm_dim(simnorm_dim, LATENT),
                context_vae=regularizer == "beta_vae",
            )
        )

    def init_state(self, key):
        state = super().init_state(key)
        key_net = jax.random.split(key, 5)[0]
        _, rk, ck = jax.random.split(key_net, 3)
        width = {"action_q": Q_FEATURES, "history_v": V_FEATURES, "context_v": CURRENT + LATENT}[self.critic_mode]
        dummy = jnp.zeros((1, width), jnp.float32)
        params = state.params.replace(
            value=self.networks.value_network.init(rk, dummy),
            cost_value=self.networks.cost_value_network.init(ck, dummy),
        )
        return state.replace(params=params, opt_state=self.optimizer.init(params))

    def _critic(self, params, observation, cost=False):
        if self.critic_mode == "action_q":
            return q_baseline(params, self.networks, observation, cost=cost)
        if self.critic_mode == "history_v":
            return v_baseline(params, self.networks, observation, cost=cost)
        return context_value(params, self.networks, observation, cost=cost)

    def _critic_targets(self, rewards, values, bootstrap, discount, truncation, targets, cost=False):
        if self.critic_mode in {"action_q", "history_v"} and self.n_steps is not None:
            targets = n_step_returns(
                rewards,
                values,
                bootstrap,
                discount,
                truncation,
                discounting=self.cost_discounting if cost else self.config.discounting,
                n_steps=self.n_steps,
            )
        return jnp.reshape(targets, (-1,))

    def _regularizer_key(self, epoch_key, indices):
        if self.coefficient == 0 or self.regularizer == "none":
            return None
        return jax.random.fold_in(jax.random.fold_in(epoch_key, 771991), indices[0])

    def _lagrange_loss(self, *args, regularizer_key=None, **kwargs):
        predictor = {"action_q": q_value, "history_v": history_value, "context_v": context_value}[self.critic_mode]
        total, metrics = ppo_lagrange_loss(*args, **kwargs, critic_fn=predictor)
        params, networks, data = args[:3]
        if self.response_coefficient:
            response, response_metrics = context_response_loss(
                params.policy, networks.policy_network, data, min_slip_speed=self.min_slip_speed
            )
            penalty = self.response_coefficient * response
            total += penalty
            metrics.update(response_metrics, **{"loss/total": total, "context/response_penalty": penalty})
        if regularizer_key is None:
            return total, metrics
        if self.regularizer == "beta_vae":
            loss, vae_metrics = context_vae_loss(
                params.policy,
                networks.policy_network,
                data.observation["critic_factors"],
                regularizer_key,
                self.vae_beta,
            )
            penalty = self.coefficient * loss
            metrics.update(vae_metrics, **{"loss/total": total + penalty, "context/vae_penalty": penalty})
            return total + penalty, metrics
        kf, kr = jax.random.split(regularizer_key)
        factors = jax.random.uniform(kf, (self.probe_count, LATENT), minval=-1.0, maxval=1.0)
        width = networks.policy_network.factor_dimension
        if width > LATENT:
            physical = args[2].observation["critic_factors"].reshape(-1, width)
            factors = physical[jax.random.randint(kf, (self.probe_count,), 0, len(physical))]
        context = encode_context(networks.policy_network, params.policy, factors)
        if self.regularizer == "mmd":
            prior = bounded_gaussian_prior(kr, self.probe_count, LATENT, self.prior_std)
            statistic = imq_mmd_squared(context, prior, self.prior_std)
        elif self.regularizer == "bounded_sigreg":
            statistic = bounded_sigreg_statistic(
                context, kr, prior_std=self.prior_std, projections=self.projections
            )
        else:
            statistic = sigreg_statistic(context / self.prior_std, kr, num_projections=self.projections)
        penalty = self.coefficient * statistic
        return total + penalty, dict(
            metrics,
            **{"loss/total": total + penalty, "context/regularizer": statistic, "context/penalty": penalty},
        )
