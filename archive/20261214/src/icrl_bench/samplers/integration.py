"""Opt-in native sampler construction/update hooks, with no global patches.

The standard PPO trainer selects these hooks with gmmvi_stabilization=true.
Historical adaptive/mixed configurations remain unchanged with the opt-in off.
Reward scores arrive already normalized by the PPO rollout path;
cost scaling and the budget beta dual remain in RewardCostGMMVISampler.
"""

import math
from copy import copy
from dataclasses import dataclass
from typing import Mapping

from icrl_bench.samplers.gmmvi import BoundedGMMVISampler, RewardCostGMMVISampler
from icrl_bench.samplers.gmmvi_core.transition_guard import Limits
from icrl_bench.samplers.stable import StabilizedGMMVISampler
from icrl_bench.samplers.uniform import UniformDRSampler


@dataclass(frozen=True)
class StabilizationOptions:
    history_batches: int = 8
    joint_kl_limit: float = 0.01
    component_kl_limit: float = 0.05
    max_backtracks: int = 24
    weight_stepsize: float = 1e-3
    max_weight_delta: float = 0.001
    max_dominant_weight: float = 0.20

    def __post_init__(self):
        if type(self.history_batches) is not int or self.history_batches < 1:
            raise ValueError("sampler_history_batch_multiplier must be a positive integer")
        if (
            not math.isfinite(self.joint_kl_limit)
            or not math.isfinite(self.component_kl_limit)
            or not 0 < self.joint_kl_limit <= self.component_kl_limit <= 1
        ):
            raise ValueError("Require finite 0 < joint KL <= component KL <= 1")
        if type(self.max_backtracks) is not int or not 0 <= self.max_backtracks <= 64:
            raise ValueError("sampler_max_backtracks must be an integer in [0,64]")
        if not math.isfinite(self.max_weight_delta) or not 0 < self.max_weight_delta <= 1:
            raise ValueError("sampler_max_weight_delta must be finite and in (0,1]")
        if not math.isfinite(self.weight_stepsize) or self.weight_stepsize <= 0:
            raise ValueError("sampler_weight_stepsize must be finite and positive")
        if not math.isfinite(self.max_dominant_weight) or not 0 < self.max_dominant_weight <= 1.0:
            raise ValueError("sampler_max_dominant_weight must be finite and in (0,1]")

    @property
    def limits(self):
        return Limits(
            self.joint_kl_limit,
            self.component_kl_limit,
            self.max_backtracks,
            self.max_weight_delta,
            self.max_dominant_weight,
        )

    @classmethod
    def from_mapping(cls, settings: Mapping):
        return cls(
            settings.get("sampler_history_batch_multiplier", 8),
            settings.get("sampler_joint_kl_limit", 0.01),
            settings.get("sampler_component_kl_limit", 0.05),
            settings.get("sampler_max_backtracks", 24),
            settings.get("sampler_weight_stepsize", 1e-3),
            settings.get("sampler_max_weight_delta", 0.001),
            settings.get("sampler_max_dominant_weight", 0.20),
        )


def build_stabilized_sampler(original, *, num_envs, options=StabilizationOptions()):
    """Return an isolated sampler for UDR, reward-only, or cost-only GMMVI.

    Reject already wrapped/mixed samplers rather than silently drop their
    state/semantics. The caller must use a full rollout score batch, not top-k.
    All construction happens before init_state; existing objects are untouched.
    """
    if type(num_envs) is not int or num_envs < 1:
        raise ValueError("num_envs must be a positive integer")
    if not isinstance(options, StabilizationOptions):
        raise TypeError("StabilizationOptions required")
    if type(original) is UniformDRSampler:
        return original
    if type(original) is BoundedGMMVISampler:
        # Legacy reward PPO selected 95% of environments. The native path
        # deliberately fits all num_envs scores and must size history likewise.
        return StabilizedGMMVISampler(
            original.low,
            original.high,
            num_components=original.num_components,
            init_std=original.init_std,
            target_beta=original.target_beta,
            num_envs=num_envs,
            history_batches=options.history_batches,
            limits=options.limits,
            weight_stepsize=options.weight_stepsize,
        )
    if type(original) is RewardCostGMMVISampler:
        reward_only = original.reward_num_envs == num_envs and original.cost_num_envs == 0
        cost_only = original.reward_num_envs == 0 and original.cost_num_envs == num_envs
        if not (reward_only or cost_only):
            raise ValueError(
                "Stabilized dual formulation requires reward-only or cost-only sampling; mixed sampling is unsupported"
            )
        result = copy(original)
        field = "reward_sampler" if reward_only else "cost_sampler"
        inner = getattr(original, field)
        if type(inner) is not BoundedGMMVISampler:
            raise ValueError("Sampler already wrapped; initialize the native hook exactly once")
        setattr(
            result,
            field,
            StabilizedGMMVISampler.from_sampler(
                inner,
                history_batches=options.history_batches,
                limits=options.limits,
                weight_stepsize=options.weight_stepsize,
            ),
        )
        return result
    raise ValueError("Expected an unwrapped UDR, reward-only, or cost-only GMMVI sampler")


def update_stabilized_sampler(
    sampler,
    state,
    samples,
    reward_scores,
    cost_scores,
    trace,
    key,
    *,
    cost_constraint_value=None,
    cost_constraint_valid=None,
):
    """Full-batch score dispatch; no top-k, extra normalization, or beta change."""
    if type(sampler) is RewardCostGMMVISampler:
        reward_only = sampler.reward_num_envs == sampler.num_envs and sampler.cost_num_envs == 0
        cost_only = sampler.reward_num_envs == 0 and sampler.cost_num_envs == sampler.num_envs
        valid_inner = (
            isinstance(sampler.reward_sampler, StabilizedGMMVISampler)
            if reward_only
            else isinstance(sampler.cost_sampler, StabilizedGMMVISampler)
            if cost_only
            else False
        )
        if not valid_inner:
            raise ValueError("Native reward-only or cost-only sampler required")
        feedback = {}
        if (cost_constraint_value is None) != (cost_constraint_valid is None):
            raise ValueError("Provide both cost feedback value and validity, or neither")
        if cost_constraint_value is not None:
            feedback = dict(
                cost_constraint_value=cost_constraint_value, cost_constraint_valid=cost_constraint_valid
            )
        return sampler.update(state, samples, reward_scores, trace, key, cost_scores=cost_scores, **feedback)
    if type(sampler) not in (UniformDRSampler, StabilizedGMMVISampler):
        raise ValueError("Only native stabilized samplers or UDR are accepted")
    if cost_constraint_value is not None or cost_constraint_valid is not None:
        raise ValueError("Budget feedback belongs only to the cost sampler")
    return sampler.update(state, samples, reward_scores, trace, key)
