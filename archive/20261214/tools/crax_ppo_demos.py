"""Collect fixed-task trials using successive native PPO-Lagrangian policies."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from crax.envs.base import State as CraxState, Wrapper
from crax.training.agents.ppo_lag import train as ppo_lag

from crax_scared_tasks import ReleasedDarkPoint, point_layouts
from icrl_bench.artifacts import log
from icrl_bench.envs.crax.dark_env import ARENA, State, make_rollout, sample_layouts
from icrl_bench.pipelines.dark_learning import WORLD, features
from icrl_bench.learners.ppo.velocity_ppo import NETWORK, PrivilegedVelocity
from icrl_bench.envs.crax.velocity_trial import VelocityTrial, encode_limit


class PointExpert(Wrapper):
    """Expose the fixed layout to the PPO demonstrator during collection."""

    def __init__(self, task, layouts):
        super().__init__(task.base)
        self.task = task
        self.layouts = jnp.asarray(layouts)

    def inputs(self, obs, budget, layout):
        return features(obs, budget, layout.reshape(-1) / ARENA)

    @property
    def observation_size(self):
        return self.task.observation_size + 1 + int(np.prod(self.layouts.shape[1:]))

    def reset(self, rng):
        choose, start = jax.random.split(rng)
        layout = self.layouts[jax.random.randint(choose, (), 0, len(self.layouts))]
        home = self.task.initial_physics(layout, start)
        zero = jnp.float32(0)
        obs = self.inputs(self.task.observe(home, jnp.int32(0)), zero, layout)
        return CraxState(home, obs, zero, zero, {"cost": zero},
                         {"home": home, "layout": layout, "budget": zero, "cost": zero})

    def step(self, state, action):
        layout = state.info["layout"]
        step = state.info["steps"]
        zero = jnp.float32(0)
        budget = jnp.where(step == 0, zero, state.info["budget"])
        trial = State(state.pipeline_state, step, jnp.int32(0), budget)
        next_state, event = self.task.step(trial, state.info["home"], layout, zero, action)
        if isinstance(self.task, ReleasedDarkPoint):
            done = event.ended.astype(jnp.float32)
        else:
            after = event.token[-self.task.observation_size:]
            outside = jnp.any(jnp.abs(after[:2]) >= 1.0)
            done = ((event.reward > 0) | outside).astype(jnp.float32)
        obs = self.inputs(self.task.observe(next_state.physics, next_state.step), next_state.budget, layout)
        info = dict(state.info, budget=next_state.budget, cost=event.cost)
        return state.replace(pipeline_state=next_state.physics, obs=obs, reward=event.reward,
                             done=done, info=info, metrics=dict(state.metrics, cost=event.cost))


def train_expert(task, args, folder):
    if isinstance(task, VelocityTrial):
        encoder = WORLD.init(jax.random.PRNGKey(args.seed), jnp.zeros(1))
        env = PrivilegedVelocity(task, encoder, (0.0,), speed_margin=0.0)

        def inputs(obs, budget, layout):
            return features(obs, jnp.maximum(budget, 0.0), encode_limit(encoder, layout))
    else:
        rng = np.random.default_rng([args.seed, 82])
        if isinstance(task, ReleasedDarkPoint):
            layouts = point_layouts(rng, args.demo_worlds, -task.alpha)
        else:
            layouts = sample_layouts(rng, args.demo_worlds, "ID")
        env = PointExpert(task, layouts)
        inputs = env.inputs

    steps, snapshots, builders = [], [], []

    def capture(step, make_policy, params):
        steps.append(int(step))
        snapshots.append(jax.device_get(params[:2]))
        builders[:] = [make_policy]
        log(folder, dict(stage="expert_checkpoint", checkpoint=len(steps), steps=int(step)))

    ppo_lag(
        environment=env, num_timesteps=args.expert_steps, episode_length=task.horizon,
        num_envs=args.expert_envs, num_eval_envs=min(args.expert_envs, 16),
        num_evals=task.episodes + 1, deterministic_eval=True, normalize_observations=True,
        unroll_length=20, num_minibatches=4, batch_size=args.expert_envs, num_updates_per_batch=4,
        learning_rate=3e-4, discounting=0.99, gae_lambda=0.95, entropy_cost=0.002,
        clipping_epsilon=0.2, max_grad_norm=0.5, safety_bound=0.0, lagrangian_coef_rate=0.3,
        initial_lambda_lagr=0.1, network_factory=NETWORK, policy_params_fn=capture, seed=args.seed,
    )
    if len(snapshots) != task.episodes or any(a >= b for a, b in zip(steps, steps[1:])):
        raise RuntimeError("Expected one increasingly trained PPO checkpoint per inner episode")
    weights = jax.tree.map(lambda *arrays: jnp.stack(arrays), *snapshots)
    make_policy = builders[0]

    def action(params, memory, obs, budget, layout, keys, _noise):
        actor = jax.tree.map(lambda x: x[memory[0].astype(jnp.int32)], params)
        return make_policy(actor)(inputs(obs, budget, layout), keys[0])[0]

    def advance(_params, memory, token):
        ended = token[task.observation_size + task.action_size + 2]
        return jnp.minimum(memory + ended, task.episodes - 1)

    return partial(make_rollout(task, action, advance, 1), weights), steps
