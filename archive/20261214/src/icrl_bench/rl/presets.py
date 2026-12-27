"""Current PPO default: signed sampler reward and conservative initial mixture spread."""

import math

from icrl_bench.rl.ppo import SamplerPPOTrainer


class DefaultPPOTrainer(SamplerPPOTrainer):
    """Per-instance native trainer with signed reward sampling feedback."""

    def __init__(self, *args, initial_cholesky_multiplier=3.0, **kwargs):
        if not math.isfinite(initial_cholesky_multiplier) or initial_cholesky_multiplier < 1:
            raise ValueError("Initial Cholesky multiplier must be finite and at least1")
        self.initial_cholesky_multiplier = float(initial_cholesky_multiplier)
        super().__init__(*args, **kwargs)

    def init_state(self, key):
        from icrl_bench.samplers.gmmvi import RewardCostGMMVISampler
        from icrl_bench.samplers.uniform import UniformDRSampler

        state = super().init_state(key)
        if isinstance(self.sampler, UniformDRSampler):
            return state
        dual = isinstance(self.sampler, RewardCostGMMVISampler)
        if dual:
            if self.sampler.reward_num_envs == 0:
                field = "cost_state"
            elif self.sampler.cost_num_envs == 0:
                field = "reward_state"
            else:
                raise ValueError("Only pure reward/cost GMMVI presets supported")
            core = getattr(state.sampler_state, field)
        else:
            core = state.sampler_state
        model = core.model_state
        gmm = model.gmm_state
        revised = core._replace(
            model_state=model._replace(
                gmm_state=gmm._replace(chol_covs=gmm.chol_covs * self.initial_cholesky_multiplier)
            )
        )
        sampler_state = state.sampler_state._replace(**{field: revised}) if dual else revised
        return state.replace(sampler_state=sampler_state)

    def _sampler_reward_scores(self, rollout_returns, raw_rollout_returns):
        return raw_rollout_returns / float(self.config.unroll_length * self.config.policy_repeat_steps) * 10
