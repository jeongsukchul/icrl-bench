"""Common PPO/PPO-Lag/CRPO and RMA-teacher entry point."""

import argparse
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import from_bytes, from_state_dict, to_bytes

from icrl_bench.artifacts import atomic, durable_bytes, log, restored, result, sha
from icrl_bench.env.factory import make_env
from icrl_bench.pipelines.f1tenth_config import load_config, trainer_config
from icrl_bench.rl.crpo import CRPOOptions, CRPOTrainer
from icrl_bench.rl.evaluation import evaluate_policy
from icrl_bench.rl.presets import DefaultPPOTrainer
from icrl_bench.rma.critics import pad_context_values
from icrl_bench.rma.teacher import RMATeacherTrainer
from icrl_bench.tracking.labels import racing_settings


def create_trainer(recipe, *, num_envs=None, seed=None):
    algorithm = recipe.get("algorithm", "ppo_lag")
    config = trainer_config(recipe)
    if algorithm not in {"ppo", "ppo_lag", "crpo", "teacher"}:
        raise ValueError("algorithm must be ppo, ppo_lag, crpo or teacher")
    if config.use_ppo_lag != (algorithm in {"ppo_lag", "teacher"}):
        raise ValueError("algorithm and ppo.use_ppo_lag disagree")
    worlds = int(num_envs or recipe.get("num_envs", 256))
    if worlds < 1 or min(config.unroll_length, config.batch_size, config.num_epochs) < 1:
        raise ValueError("Positive environment, rollout, minibatch and epoch counts required")
    if worlds * config.unroll_length % config.batch_size:
        raise ValueError("num_envs * rollout_length must be divisible by minibatch_size")
    seed = int(recipe.get("seed", 0) if seed is None else seed)
    env = make_env(
        recipe, config, num_envs=worlds, seed=seed, mode="teacher" if algorithm == "teacher" else None
    )
    if algorithm == "teacher":
        trainer = RMATeacherTrainer(
            env,
            config,
            **recipe.get("teacher", {}),
            initial_cholesky_multiplier=recipe.get("sampler_initial_cholesky_multiplier", 3.0),
        )
    elif algorithm == "crpo":
        trainer = CRPOTrainer(env, config, options=CRPOOptions(**recipe.get("crpo", {})))
    else:
        trainer = DefaultPPOTrainer(
            env, config, initial_cholesky_multiplier=recipe.get("sampler_initial_cholesky_multiplier", 3.0)
        )
    return trainer, seed


def freeze_sampler(trainer, source):
    """Reuse a frozen physical proposal explicitly; never load an inference bank."""
    source = Path(source).resolve()
    if not trainer.config.domain_randomization:
        raise ValueError("A frozen sampler requires domain_randomization=true")
    recipe = json.loads((source / "recipe.json").read_text())
    reference, _ = create_trainer(recipe)
    if reference.config.sampler == "uniform":
        raise ValueError("A frozen proposal must come from an adaptive sampler run")
    if reference.env.batch_size != trainer.env.batch_size:
        raise ValueError("Frozen sampler requires the original environment batch size")
    for key in ["low", "high"]:
        if not np.array_equal(getattr(reference.env.domain_spec, key), getattr(trainer.env.domain_spec, key)):
            raise ValueError("Frozen proposal ranges differ from this run")
    template = reference.sampler.init(jax.random.PRNGKey(0), reference.env.domain_spec.nominal_vector)
    saved = restored(source / "latest.msgpack")["sampler_state"]
    sampler_state = jax.tree_util.tree_map(jnp.asarray, from_state_dict(template, saved))
    trainer._frozen_domain_sampler = (reference.sampler, sampler_state)
    trainer.sampler_updates_enabled = False
    return dict(
        path=str(source),
        checkpoint_sha256=sha(source / "latest.msgpack"),
        recipe_sha256=sha(source / "recipe.json"),
    )


def run(recipe, output, *, updates=None, resume=None, initialize=None, frozen_sampler_from=None):
    trainer, seed = create_trainer(recipe)
    config, env = trainer.config, trainer.env
    output = Path(output)
    output.mkdir(parents=True, exist_ok=bool(resume))
    if resume and initialize:
        raise ValueError("Choose resume or initialize")
    if resume:
        previous = json.loads((output / "recipe.json").read_text())
        if previous != recipe:
            raise ValueError("Resume requires the exact saved recipe")
    else:
        atomic(output / "recipe.json", recipe)
    inputs = json.loads((output / "inputs.json").read_text()) if resume else {}
    if resume and inputs.get("track") != env.track_source:
        raise ValueError("Track CSV changed since the saved run")
    source = (
        frozen_sampler_from
        or recipe.get("frozen_sampler_from")
        or (inputs.get("frozen_sampler") or {}).get("path")
    )
    frozen = freeze_sampler(trainer, source) if source else None
    if resume and inputs.get("frozen_sampler") != frozen:
        raise ValueError("Frozen sampler changed since the saved run")
    if not resume:
        atomic(
            output / "inputs.json",
            dict(
                initialization_sha256=sha(initialize) if initialize else None,
                frozen_sampler=frozen,
                context_proposals="continuous Uniform[-1,1]^8; no finite bank",
                track=env.track_source,
            ),
        )
    state = trainer.init_state(jax.random.PRNGKey(seed))
    if resume:
        state = from_bytes(state, Path(resume).read_bytes())
    elif initialize:
        saved = restored(initialize)
        params = saved["params"]
        if recipe.get("algorithm") == "teacher":
            from icrl_bench.rma.context import expand_teacher_params, read_vehicle_context_normalization

            initial_recipe = Path(initialize).parent / "recipe.json"
            source_options = (
                json.loads(initial_recipe.read_text()).get("teacher", {}) if initial_recipe.exists() else {}
            )
            source_normalization = read_vehicle_context_normalization(
                source_options.get("vehicle_context_normalization")
            )
            params = expand_teacher_params(
                params,
                state.params,
                source_normalization=source_normalization,
                target_normalization=trainer.networks.policy_network.vehicle_context_normalization,
            )
        value, cost = params["value"], params["cost_value"]
        if recipe.get("algorithm") == "teacher" and trainer.critic_mode == "action_q":
            if value["params"]["Dense_0"]["kernel"].shape[0] == 106:
                value, cost = (pad_context_values(x, action_q=True) for x in (value, cost))
        params = state.params.replace(policy=params["policy"], value=value, cost_value=cost)
        # Warm initialization deliberately starts new optimizer/environment counters.
        state = state.replace(params=params, opt_state=trainer.optimizer.init(params))
        if hasattr(state, "lambda_lagr"):
            state = state.replace(
                **{key: saved[key] for key in ["lambda_lagr", "lagrangian_cost_ema"] if key in saved}
            )
    step = jax.jit(trainer.training_step)
    physical_per_update = env.batch_size * config.unroll_length * config.policy_repeat_steps
    count = int(
        updates
        if updates is not None
        else recipe.get("updates", math.ceil(config.total_timesteps / physical_per_update))
    )
    if count < 1:
        raise ValueError("updates must be positive")
    interval = max(1, int(recipe.get("checkpoint_every", 32)))
    evaluated = max(0, int(recipe.get("evaluate_every", 0)))
    wandb_run = None
    if recipe.get("wandb", {}).get("enabled", False):
        import wandb

        settings = racing_settings(recipe, seed, count)
        wandb_run = wandb.init(config=recipe, dir=str(output), **settings)
    started = time.perf_counter()
    try:
        if count < int(state.update_steps):
            raise ValueError("The requested target precedes this checkpoint")
        for _ in range(int(state.update_steps), count):
            state, metrics = step(state)
            row = {k: float(v) for k, v in jax.device_get(metrics).items()}
            if not all(np.isfinite(list(row.values()))):
                raise FloatingPointError("Non-finite training metrics; last checkpoint retained")
            if any(value > 0 for key, value in row.items() if key.endswith("nonfinite_update_rejected")):
                raise FloatingPointError(
                    "A non-finite optimizer proposal was rejected; last checkpoint retained"
                )
            update = int(state.update_steps)
            row.update(update=update, seconds=time.perf_counter() - started)
            if evaluated and update % evaluated == 0:
                eval_env = make_env(
                    recipe,
                    config,
                    num_envs=int(recipe.get("eval_worlds", config.num_eval_envs or 128)),
                    seed=seed,
                    auto_reset=False,
                    mode="teacher" if recipe.get("algorithm") == "teacher" else None,
                    cross_probability=0.0,
                )
                key = jax.random.fold_in(jax.random.PRNGKey(seed + 10000), update)
                theta = (
                    eval_env.sample_uniform_params(key)
                    if config.eval_domain_randomization
                    else eval_env.nominal_dynamics_params
                )
                evaluation = evaluate_policy(
                    eval_env,
                    trainer.make_policy(state.params, deterministic=True),
                    key,
                    theta,
                    config.eval_episode_steps // config.policy_repeat_steps,
                    episodes_per_dynamics=config.eval_episodes_per_dynamics,
                    safety_bound=config.safety_bound,
                )
                row.update(
                    {
                        "evaluation/" + k.removeprefix("eval/"): float(v)
                        for k, v in jax.device_get(evaluation.metrics).items()
                    }
                )
            log(output, row)
            if wandb_run:
                wandb_run.log(row, step=update)
            if update % interval == 0:
                durable_bytes(output / "latest.msgpack", to_bytes(state))
        durable_bytes(output / "latest.msgpack", to_bytes(state))
        durable_bytes(output / "policy.msgpack", to_bytes(dict(params=state.params)))
        result(
            output,
            updates=int(state.update_steps),
            policy_actions=int(state.env_steps),
            physical_steps=int(state.env_steps) * config.policy_repeat_steps,
            checkpoint_sha256=sha(output / "latest.msgpack"),
            policy_sha256=sha(output / "policy.msgpack"),
            recipe_sha256=sha(output / "recipe.json"),
            seconds=time.perf_counter() - started,
        )
    finally:
        if wandb_run:
            wandb_run.finish()
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--resume")
    parser.add_argument("--initialize", help="Policy/critics warm start; a new run with fresh counters")
    parser.add_argument("--frozen-sampler-from", help="Adaptive sampler run using the same domain ranges")
    args = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    run(
        load_config(args.config),
        args.output,
        updates=args.updates,
        resume=args.resume,
        initialize=args.initialize,
        frozen_sampler_from=args.frozen_sampler_from,
    )


if __name__ == "__main__":
    main()
