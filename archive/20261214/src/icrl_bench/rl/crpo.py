"""Constrained Rectified Policy Optimization for the existing JAX racing env.

CRAX semantics: start in reward mode,hold the selected actor objective for
all minibatches,and choose the NEXT mode after SGD using observed cost.
Both critics use their own GAE. There is no policy Lagrange multiplier.

The default per_step mode matches CRAX's last-SGD-epoch cost statistic.
completed_episode is an explicit racing extension for collision probability:
unfinished episodes never count as collision-free completed episodes,and a
missing completed batch holds the previous mode. No EMA is applied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import flax
import jax
import jax.numpy as jnp
import optax

from icrl_bench.rl.constraints import completed_episode_costs
from icrl_bench.rl.crpo_loss import crpo_gae, crpo_loss, select_regime
from icrl_bench.rl.evaluation import generate_adv_unroll
from icrl_bench.rl.losses import approx_reverse_kl, flatten_transition, normalize_advantages
from icrl_bench.rl.networks import normal_tanh_log_prob
from icrl_bench.rl.ppo import SamplerPPOConfig, SamplerPPOTrainer
from icrl_bench.samplers.uniform import UniformDRSampler


@dataclass(frozen=True)
class CRPOOptions:
    eta: float = 0.0
    feedback_mode: str = "per_step"
    min_completed_episodes: int = 1
    objective_timing: str = "previous_rollout"

    def __post_init__(self):
        if not math.isfinite(self.eta) or self.eta < 0:
            raise ValueError("CRPO eta must be finite and non-negative")
        if self.feedback_mode not in {"per_step", "completed_episode"}:
            raise ValueError("CRPO feedback_mode must be per_step or completed_episode")
        if type(self.min_completed_episodes) is not int or self.min_completed_episodes < 1:
            raise ValueError("CRPO min_completed_episodes must be a positive integer")
        if self.objective_timing not in {"previous_rollout", "current_rollout"}:
            raise ValueError("Invalid CRPO objective timing")


@flax.struct.dataclass
class CRPOTrainingState:
    params: Any
    opt_state: Any
    sampler_state: Any
    env_state: Any
    key: jax.Array
    env_steps: jax.Array
    update_steps: jax.Array
    regime: jax.Array
    cost_estimate: jax.Array
    feedback_valid: jax.Array
    episode_cost_accumulator: jax.Array
    pending_cost_sum: jax.Array
    pending_episode_count: jax.Array


class CRPOTrainer(SamplerPPOTrainer):
    """Independent trainer;the existing PPO/PPO-Lag code is unchanged."""

    def __init__(self, env, config: SamplerPPOConfig | None = None, networks=None, *, options=None):
        config = config or SamplerPPOConfig()
        self.options = options or CRPOOptions()
        if self.options.objective_timing == "current_rollout":
            if self.options.feedback_mode != "per_step" or config.safety_bound != 0 or self.options.eta != 0:
                raise ValueError("The current-rollout recipe requires per-step feedback and budget=eta=0")
            if config.unroll_length * env.batch_size % config.batch_size:
                raise ValueError("Current-rollout CRPO requires complete minibatch coverage")
        if config.use_ppo_lag:
            raise ValueError("CRPO requires use_ppo_lag=false;it has no policy dual update")
        if config.normalize_lagrangian_objective:
            raise ValueError("Lagrangian objective normalization does not apply to CRPO")
        if not math.isfinite(config.safety_bound) or config.safety_bound < 0:
            raise ValueError("CRPO safety_bound must be finite and non-negative")
        if self.options.feedback_mode == "completed_episode" and config.reset_state_on_rollout:
            raise ValueError("Completed-episode CRPO requires continuous state across rollouts")
        if config.num_epochs < 1 or config.batch_size < 1 or config.unroll_length < 1:
            raise ValueError("Positive PPO epochs,minibatch size,and rollout length required")
        if config.sampler_update_freq < 1:
            raise ValueError("CRPO sampler_update_freq must be positive")
        if config.collision_reward_penalty:
            raise ValueError("CRPO uses separate raw reward/cost objectives;disable collision_reward_penalty")
        super().__init__(env, config, networks)
        if not isinstance(self.sampler, UniformDRSampler) and not self._native_sampler_stabilization:
            raise ValueError("Adaptive CRPO DR requires the native stabilized sampler path")
        # DR cost-beta optimization remains a separate episodic-budget dual.
        # This does not introduce a Lagrange multiplier into the CRPO actor.
        if hasattr(self.sampler, "cost_budget"):
            self.sampler.cost_budget = float(config.safety_bound)

    @property
    def feedback_budget(self):
        if self.options.feedback_mode == "completed_episode":
            return float(self.config.safety_bound)
        # Cost is summed over action_repeat physical steps,so this is the
        # matching number of policy decisions in an episode. At repeat=1
        # this is exactly CRAX's safety_bound/episode_length conversion.
        length = max(1, math.ceil(self.env.env.max_episode_steps / self.config.policy_repeat_steps))
        return float(self.config.safety_bound) / length

    def init_state(self, key):
        native = super().init_state(key)
        return CRPOTrainingState(
            params=native.params,
            opt_state=native.opt_state,
            sampler_state=native.sampler_state,
            env_state=native.env_state,
            key=native.key,
            env_steps=native.env_steps,
            update_steps=native.update_steps,
            regime=jnp.asarray(1.0, jnp.float32),
            cost_estimate=jnp.asarray(0.0, jnp.float32),
            feedback_valid=jnp.asarray(False),
            episode_cost_accumulator=native.episode_cost_accumulator,
            pending_cost_sum=jnp.asarray(0.0, jnp.float32),
            pending_episode_count=jnp.asarray(0.0, jnp.float32),
        )

    def training_step(self, state: CRPOTrainingState):
        cfg = self.config
        _, sample_key, reset_key, rollout_key, update_key = jax.random.split(state.key, 5)
        dynamics, log_prob, trace = self._sample_training_dynamics(state.sampler_state, sample_key)
        start = (
            self.env.reset(reset_key, dynamics)
            if cfg.reset_state_on_rollout
            else self.env.with_dynamics_params(state.env_state, dynamics)
        )
        final_env, data = generate_adv_unroll(
            self.env, start, dynamics, self.make_policy(state.params), rollout_key, cfg.unroll_length
        )
        costs = data.extras["state_extras"]["cost"]
        regime = (
            select_regime(jnp.mean(costs), self.feedback_budget, self.options.eta)
            if self.options.objective_timing == "current_rollout"
            else state.regime
        )
        values = self.networks.value_network.apply(state.params.value, data.observation["value_obs"])
        bootstrap = self.networks.value_network.apply(state.params.value, final_env.obs["value_obs"])
        cost_values = self.networks.cost_value_network.apply(
            state.params.cost_value, data.observation["value_obs"]
        )
        cost_bootstrap = self.networks.cost_value_network.apply(
            state.params.cost_value, final_env.obs["value_obs"]
        )
        truncation = data.extras["state_extras"]["truncation"]
        targets, advantages = crpo_gae(
            data.reward,
            values,
            bootstrap,
            data.discount,
            truncation,
            gae_lambda=cfg.gae_lambda,
            discounting=cfg.discounting,
        )
        cost_targets, cost_advantages = crpo_gae(
            costs,
            cost_values,
            cost_bootstrap,
            data.discount,
            jnp.zeros_like(truncation) if cfg.cost_terminal_at_time_limit else truncation,
            gae_lambda=self.cost_gae_lambda,
            discounting=self.cost_discounting,
        )
        flat = flatten_transition(data)
        rt, ra, ct, ca = [jnp.reshape(x, (-1,)) for x in (targets, advantages, cost_targets, cost_advantages)]
        reward_std, cost_std = jnp.std(ra), jnp.std(ca)
        rollout_normalization = cfg.advantage_normalization_scope == "rollout"
        normalize_cost = (
            cfg.normalize_advantage if cfg.normalize_cost_advantage is None else cfg.normalize_cost_advantage
        )
        if rollout_normalization:
            if cfg.normalize_advantage:
                ra = normalize_advantages(ra)
            if normalize_cost:
                ca = normalize_advantages(ca, cfg.cost_advantage_std_floor)
            elif cfg.center_cost_advantage:
                ca = ca - jnp.mean(ca)
        size = min(cfg.batch_size, rt.shape[0])
        batches = rt.shape[0] // size
        used = batches * size
        epoch_key, sampler_key, next_key = jax.random.split(update_key, 3)
        epoch_keys = jax.random.split(epoch_key, cfg.num_epochs)

        def epoch(carry, key):
            indices = jax.random.permutation(key, rt.shape[0])[:used].reshape((batches, size))

            def minibatch(carry, indices):
                params, opt_state, halted = carry
                batch = jax.tree_util.tree_map(lambda x: x[indices], flat)

                def loss(p):
                    return crpo_loss(
                        p,
                        self.networks,
                        batch,
                        rt[indices],
                        ra[indices],
                        ct[indices],
                        ca[indices],
                        regime,
                        clipping_epsilon=cfg.clipping_epsilon,
                        entropy_cost=cfg.entropy_cost,
                        value_cost=cfg.value_cost,
                        normalize_advantage=cfg.normalize_advantage and not rollout_normalization,
                        normalize_cost_advantage=normalize_cost and not rollout_normalization,
                        cost_advantage_std_floor=cfg.cost_advantage_std_floor,
                        center_cost_advantage=cfg.center_cost_advantage and not rollout_normalization,
                    )

                (value, metrics), grads = jax.value_and_grad(loss, has_aux=True)(params)
                if cfg.max_grad_norm is not None:

                    def clip(g):
                        scale = jnp.minimum(1.0, cfg.max_grad_norm / jnp.maximum(optax.global_norm(g), 1e-8))
                        return jax.tree_util.tree_map(lambda x: x * scale, g)

                    grads = grads.replace(
                        policy=clip(grads.policy), value=clip(grads.value), cost_value=clip(grads.cost_value)
                    )
                updates, new_opt = self.optimizer.update(grads, opt_state, params)
                new_params = optax.apply_updates(params, updates)
                finite = jnp.isfinite(value) & jnp.all(
                    jnp.stack(
                        [
                            jnp.all(jnp.isfinite(x))
                            for x in jax.tree_util.tree_leaves((grads, new_params, new_opt))
                        ]
                    )
                )
                kl = jnp.asarray(0.0)
                exceeded = jnp.asarray(False)
                if cfg.target_kl is not None:
                    mean, std = self.networks.policy_network.apply(
                        new_params.policy, batch.observation["actor_obs"]
                    )
                    kl = approx_reverse_kl(batch.log_prob, normal_tanh_log_prob(mean, std, batch.raw_action))
                    exceeded = ~jnp.isfinite(kl) | (kl > 1.5 * cfg.target_kl)
                accepted = ~halted & finite & ~exceeded
                params, opt_state = jax.lax.cond(
                    accepted, lambda _: (new_params, new_opt), lambda _: (params, opt_state), None
                )
                halted = halted | ~finite | exceeded
                metrics = dict(
                    metrics,
                    **{
                        "train/update_accepted": accepted.astype(jnp.float32),
                        "train/nonfinite_update_rejected": (~finite).astype(jnp.float32),
                        "train/candidate_kl": kl,
                    },
                )
                return (params, opt_state, halted), metrics

            return jax.lax.scan(minibatch, carry, indices)

        (params, opt_state, halted), all_metrics = jax.lax.scan(
            epoch, (state.params, state.opt_state, jnp.asarray(False)), epoch_keys
        )
        metrics = jax.tree_util.tree_map(jnp.mean, all_metrics)
        carry, sums, counts = completed_episode_costs(
            costs,
            data.done,
            jnp.zeros_like(state.episode_cost_accumulator)
            if cfg.reset_state_on_rollout
            else state.episode_cost_accumulator,
        )
        count = jnp.sum(counts)
        completed_cost = jnp.sum(sums) / jnp.maximum(count, 1.0)
        pending_sum = state.pending_cost_sum + jnp.sum(sums)
        pending_count = state.pending_episode_count + count
        if self.options.feedback_mode == "completed_episode":
            valid = pending_count >= self.options.min_completed_episodes
            observed = pending_sum / jnp.maximum(pending_count, 1.0)
            cost_estimate = jnp.where(valid, observed, state.cost_estimate)
            next_pending_sum = jnp.where(valid, 0.0, pending_sum)
            next_pending_count = jnp.where(valid, 0.0, pending_count)
        else:
            valid = jnp.asarray(True)
            # CRAX's post_step_fn reads mean_cost[-1]:mean across the last
            # SGD epoch's minibatches,not just its final minibatch.
            cost_estimate = jnp.mean(all_metrics["constraint/mean_cost"][-1])
            next_pending_sum, next_pending_count = jnp.asarray(0.0), jnp.asarray(0.0)
        next_regime = jnp.where(
            valid, select_regime(cost_estimate, self.feedback_budget, self.options.eta), state.regime
        )
        raw_returns = jnp.sum(data.reward, axis=0)
        rollout_costs = jnp.sum(costs, axis=0)
        scores = raw_returns / float(cfg.unroll_length * cfg.policy_repeat_steps) * 10
        feedback = {}
        if hasattr(self.sampler, "cost_sampler"):
            split = self.sampler.reward_num_envs
            sampler_count = jnp.sum(counts[split:])
            feedback = dict(
                cost_constraint_value=jnp.sum(sums[split:]) / jnp.maximum(sampler_count, 1.0),
                cost_constraint_valid=sampler_count > 0,
            )
        if self.sampler_updates_enabled:
            if self._native_sampler_stabilization:
                from icrl_bench.samplers.integration import update_stabilized_sampler

                proposal = update_stabilized_sampler(
                    self.sampler,
                    state.sampler_state,
                    dynamics,
                    scores,
                    rollout_costs,
                    trace,
                    sampler_key,
                    **feedback,
                )
            else:
                proposal = self.sampler.update(state.sampler_state, dynamics, scores, trace, sampler_key)
            update_sampler = jnp.asarray(cfg.domain_randomization and self.sampler_updates_enabled) & (
                state.update_steps % cfg.sampler_update_freq == 0
            )
            sampler_state = jax.lax.cond(
                update_sampler, lambda _: proposal.state, lambda _: state.sampler_state, None
            )
            sampler_metrics = jax.tree_util.tree_map(
                lambda x: jnp.where(update_sampler, x, jnp.zeros_like(x)), proposal.metrics
            )
        else:
            sampler_state = state.sampler_state
            sampler_metrics = {"sampler/frozen": jnp.asarray(1.0, jnp.float32)}

        steps = state.env_steps + cfg.unroll_length * self.env.batch_size
        params = self._apply_log_std_schedule(params, steps)
        next_state = state.replace(
            params=params,
            opt_state=opt_state,
            sampler_state=sampler_state,
            env_state=final_env,
            key=next_key,
            env_steps=steps,
            update_steps=state.update_steps + 1,
            regime=next_regime,
            cost_estimate=cost_estimate,
            feedback_valid=valid,
            episode_cost_accumulator=carry,
            pending_cost_sum=next_pending_sum,
            pending_episode_count=next_pending_count,
        )
        metrics.update(
            {
                "training/algorithm/crpo": jnp.asarray(1.0),
                "training/crpo/regime_used": regime,
                "training/crpo/regime_next": next_regime,
                "training/crpo/optimize_reward": regime,
                "training/crpo/optimize_cost": 1 - regime,
                "training/crpo/cost_estimate": cost_estimate,
                "training/crpo/budget": jnp.asarray(self.feedback_budget),
                "training/crpo/eta": jnp.asarray(self.options.eta),
                "training/crpo/cost_violation": cost_estimate - self.feedback_budget,
                "training/crpo/feedback_valid": valid.astype(jnp.float32),
                "training/crpo/completed_episode_feedback": jnp.asarray(
                    self.options.feedback_mode == "completed_episode", jnp.float32
                ),
                "training/crpo/pending_episode_count": next_pending_count,
                "training/episode/completed_count": count,
                "training/episode/completed_cost_mean": completed_cost,
                "training/episode/partial_cost_mean": jnp.mean(carry),
                "training/reward/rollout_return_mean": jnp.mean(raw_returns),
                "training/cost/rollout_cost_mean": jnp.mean(rollout_costs),
                "training/cost/step_cost_mean": jnp.mean(costs),
                "training/collision/rollout_rate": jnp.mean((rollout_costs > 0).astype(jnp.float32)),
                "training/optimization/minibatches_accepted": jnp.sum(all_metrics["train/update_accepted"]),
                "training/optimization/minibatches_total": jnp.asarray(cfg.num_epochs * batches),
                "training/optimization/early_stopped": halted.astype(jnp.float32),
                "training/optimization/nonfinite_update_rejected": jnp.max(
                    all_metrics["train/nonfinite_update_rejected"]
                ),
                "training/optimization/max_candidate_kl": jnp.max(all_metrics["train/candidate_kl"]),
                "training/optimization/loss_policy": metrics["loss/policy"],
                "training/critic/reward_loss": metrics["loss/value"],
                "training/critic/cost_loss": metrics["loss/cost_value"],
                "training/advantage/reward_std_raw": reward_std,
                "training/advantage/cost_std_raw": cost_std,
                "training/progress/env_steps": steps,
                "training/progress/update_steps": next_state.update_steps,
                **{f"training/sampler/{k.removeprefix('sampler/')}": v for k, v in sampler_metrics.items()},
            }
        )
        return next_state, metrics
