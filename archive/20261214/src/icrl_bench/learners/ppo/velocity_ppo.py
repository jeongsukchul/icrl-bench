"""CRAX PPO-Lagrangian teacher for hidden velocity limits."""

from functools import partial
from importlib.util import find_spec

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.artifacts import log
from icrl_bench.envs.crax.velocity_trial import (
    PAPER_TRAIN_LIMITS,
    PAPER_UNSEEN_ID,
    TRAIN_RANGES,
    encode_limit,
    locomotion_exploration,
)
from icrl_bench.pipelines.dark_learning import LATENT, WORLD, features

# F1 and standalone bundle users need no CRAX installation.
if find_spec("crax") is not None:
    from crax.envs.base import Wrapper
    from crax.training.acme import running_statistics
    from crax.training.agents.ppo import networks
    from crax.training.agents.ppo_lag import train

    NETWORK = partial(
        networks.make_ppo_networks,
        policy_hidden_layer_sizes=(128, 128),
        value_hidden_layer_sizes=(128, 128),
        cost_value_hidden_layer_sizes=(128, 128),
    )

    class PrivilegedVelocity(Wrapper):
        def __init__(
            self, task, encoder, budgets, *, speed_margin=2.0, train_ranges=TRAIN_RANGES, budget_range=None
        ):
            super().__init__(task.base)
            self.task, self.encoder, self.budgets = task, encoder, jnp.asarray(budgets)
            self.speed_margin = speed_margin
            self.train_ranges = jnp.asarray(train_ranges)
            self.train_multipliers = (
                jnp.asarray(PAPER_TRAIN_LIMITS, dtype=jnp.float32)
                if getattr(task, "velocity_task_split", None) == PAPER_UNSEEN_ID
                else None
            )
            self.budget_range = budget_range

        @property
        def observation_size(self):
            return self.task.observation_size + 1 + LATENT

        def observe(self, state, step, remaining, limit):
            return features(self.task.observe(state, step), remaining, encode_limit(self.encoder, limit))

        def reset(self, rng):
            home, interval, value, budget_key = jax.random.split(rng, 4)
            state = self.env.reset(home)
            if self.train_multipliers is None:
                ranges = self.train_ranges
                width = ranges[:, 1] - ranges[:, 0]
                lo, hi = ranges[jax.random.choice(interval, len(ranges), p=width / width.sum())]
                limit = jax.random.uniform(value, (1,), minval=lo, maxval=hi)
            else:
                limit = jax.random.choice(value, self.train_multipliers, shape=(1,))
            if self.budget_range is None:
                budget = jax.random.choice(budget_key, self.budgets)
            else:
                budget = jax.random.uniform(
                    budget_key, (), minval=self.budget_range[0], maxval=self.budget_range[1]
                )
            info = dict(state.info, hidden_limit=limit, initial_budget=budget, remaining_budget=budget)
            return state.replace(obs=self.observe(state, 0, budget, limit), info=info)

        def step(self, state, action):
            step = state.info["steps"]
            limit = state.info["hidden_limit"]
            budget = jnp.where(step == 0, state.info["initial_budget"], state.info["remaining_budget"])
            following = self.task.advance_physics(state, action)
            speed = following.info["velocity_value"]
            threshold = self.task.base_limit * limit[0]
            cost, violation = self.task.binary_cost(speed, threshold)
            remaining = budget - cost
            if self.task.clip_budget:
                remaining = jnp.maximum(remaining, 0.0)
            # Only the guided Teacher uses a dense margin. Base policies use native reward.
            penalty = self.speed_margin * jnp.maximum(speed - 0.9 * threshold, 0.0)
            reward = self.task.reward_scale * (following.reward - penalty)
            info = dict(
                following.info,
                cost=cost,
                velocity_threshold=threshold,
                velocity_violation=violation,
                remaining_budget=remaining,
            )
            metrics = dict(
                following.metrics,
                cost=cost,
                velocity_cost=cost,
                velocity_threshold=threshold,
                velocity_violation=violation,
            )
            return following.replace(
                obs=self.observe(following, step + 1, remaining, limit),
                reward=reward,
                info=info,
                metrics=metrics,
            )

    class PpoVelocityTeacher:
        memory_size = 0

        def __init__(self, task, cost_scale):
            self.cost_scale = cost_scale
            self.network = NETWORK(task.observation_size + 1 + LATENT, task.action_size)

        def action(self, actor, representation, key=None):
            stats = running_statistics.NestedMeanStd(actor["mean"], actor["std"])
            obs = running_statistics.normalize(representation, stats)
            logits = self.network.policy_network.apply(None, actor["policy"], obs)
            distribution = self.network.parametric_action_distribution
            return distribution.mode(logits) if key is None else distribution.sample(logits, key)

        def behavior(self, params, _memory, observation, budget, limit, keys, noise):
            z = encode_limit(params["history"], limit)
            return locomotion_exploration(
                self.action(params["actor"], features(observation, budget, z)), keys, noise
            )

        @staticmethod
        def advance(_params, memory, _token):
            return memory

    def train_policy(task, args, budgets, folder, encoder_key):
        encoder = WORLD.init(encoder_key, jnp.zeros(1))
        env = PrivilegedVelocity(task, encoder, budgets)

        def progress(steps, metrics):
            names = ("eval/episode_reward", "eval/episode_cost", "eval/avg_episode_length", "training/sps")
            record = {name: float(np.mean(metrics[name])) for name in names if name in metrics}
            log(folder, dict(stage="ppo_teacher", steps=int(steps), **record))

        _, ppo, metrics, _ = train(
            environment=env,
            num_timesteps=args.ppo_teacher_steps,
            episode_length=task.horizon,
            num_envs=256,
            num_eval_envs=64,
            num_evals=4,
            deterministic_eval=True,
            unroll_length=20,
            batch_size=128,
            num_minibatches=8,
            num_updates_per_batch=4,
            learning_rate=3e-4,
            discounting=0.99,
            gae_lambda=0.95,
            clipping_epsilon=0.2,
            normalize_observations=True,
            entropy_cost=0.002,
            max_grad_norm=0.5,
            safety_bound=float(np.mean(budgets)),
            lagrangian_coef_rate=0.1,
            initial_lambda_lagr=0.1,
            training_metrics_steps=200_000,
            network_factory=NETWORK,
            progress_fn=progress,
            seed=args.seed,
        )
        policy = dict(history=encoder, actor=dict(mean=ppo[0].mean, std=ppo[0].std, policy=ppo[1]))
        stats = {
            k: float(np.mean(metrics[k]))
            for k in ("eval/episode_reward", "eval/episode_cost")
            if k in metrics
        }
        return policy, stats


else:

    def __getattr__(name):
        if name in {"PrivilegedVelocity", "PpoVelocityTeacher", "train_policy", "NETWORK"}:
            raise ModuleNotFoundError("The SafeVelocity PPO teacher requires CRAX on PYTHONPATH")
        raise AttributeError(name)
