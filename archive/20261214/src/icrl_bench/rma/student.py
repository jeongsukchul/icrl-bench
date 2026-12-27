"""Causal MLP adaptation with frozen Teacher critics by default."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import from_bytes, to_bytes

from icrl_bench.artifacts import atomic, durable_bytes, log, restored, result, sha
from icrl_bench.pipelines.f1tenth_config import load_config, merge, trainer_config
from icrl_bench.env.factory import make_env
from icrl_bench.rl.evaluation import generate_adv_unroll
from icrl_bench.rl.losses import compute_gae
from icrl_bench.rl.networks import SamplerPPONetworkParams, sample_action
from icrl_bench.rma.adapter import (
    adapter_architecture,
    adapter_frame_widths,
    adapter_history_length,
    trim_adapter_history,
)
from icrl_bench.rma.critics import StudentContextActor, critic_features, q_baseline
from icrl_bench.rma.models import HISTORY, PAIR, validate_history_length
from icrl_bench.rma.returns import n_step_returns
from icrl_bench.pipelines.f1tenth import create_trainer, freeze_sampler


def run(teacher_run, recipe, output, *, chunks=None, resume=None, adapter_init=None):
    teacher_run, output = Path(teacher_run), Path(output)
    original_recipe = json.loads((teacher_run / "recipe.json").read_text())
    if original_recipe["algorithm"] != "teacher":
        raise ValueError("Student adaptation requires a Teacher run")
    recipe = merge(original_recipe, recipe)
    for key in ("vehicle_context_normalization", "simnorm_dim"):
        if recipe.get("teacher", {}).get(key) != original_recipe.get("teacher", {}).get(key):
            raise ValueError(f"Student must use the frozen Teacher's {key}")
    recipe["algorithm"] = "teacher"
    config = trainer_config(recipe)
    worlds, seed = int(recipe["num_envs"]), int(recipe.get("seed", 0))
    length, minibatch = config.unroll_length, config.batch_size
    if worlds * length % minibatch:
        raise ValueError("Student rollout must divide into complete minibatches")
    options = recipe.get("student", {})
    previous_manifest = json.loads((output / "manifest.json").read_text()) if resume else None
    # Resuming a legacy checkpoint keeps the optimization protocol it used before this option existed.
    recorded_training = previous_manifest.get("train_critics", True) if previous_manifest else False
    train_critics = options.get("train_critics", recorded_training)
    if not isinstance(train_critics, bool):
        raise ValueError("student.train_critics must be a boolean")
    if train_critics and original_recipe.get("teacher", {}).get("critic_mode", "action_q") != "action_q":
        raise ValueError("Student critic updates require an action-Q Teacher")
    history_length = validate_history_length(options.get("history_length", HISTORY))
    architecture = options.get("adapter_architecture", "mlp")
    count = int(chunks if chunks is not None else options.get("chunks", 102))
    refresh = int(options.get("domain_refresh_chunks", 2))
    if min(count, refresh) < 1:
        raise ValueError("Positive chunk and refresh counts required")
    reference, _ = create_trainer(original_recipe, num_envs=worlds, seed=seed)
    teacher_inputs = json.loads((teacher_run / "inputs.json").read_text())
    if teacher_inputs.get("track") != reference.env.track_source:
        raise ValueError("Teacher track CSV changed")
    frozen_source = teacher_inputs.get("frozen_sampler")
    if frozen_source and freeze_sampler(reference, frozen_source["path"]) != frozen_source:
        raise ValueError("Teacher physical proposal changed")
    env = make_env(
        recipe,
        config,
        num_envs=worlds,
        seed=seed,
        mode="student",
        cross_probability=float(options.get("cross_probability", 0.1)),
    )
    saved = restored(teacher_run / "latest.msgpack")
    teacher_params = saved["params"]["policy"]
    teacher = reference.networks.policy_network
    policy = StudentContextActor(
        teacher, history_length=history_length, adapter_architecture=architecture,
        adapter_frame_widths=options.get("adapter_frame_widths"),
    )
    networks = reference.networks._replace(policy_network=policy)
    adapter_module = policy.adapter
    initial_history_length = None
    if adapter_init:
        adapter = restored(adapter_init)
        if "params" in adapter and "policy" in adapter["params"]:
            adapter = adapter["params"]["policy"]["adapter"]
        elif "adapter" in adapter:
            adapter = adapter["adapter"]
        if (
            adapter_architecture(adapter) != architecture
            or adapter_frame_widths(adapter) != getattr(adapter_module, "frame_widths", None)
        ):
            raise ValueError("Student adapter initialization must match the configured architecture and frame widths")
        initial_history_length = adapter_history_length(adapter)
        adapter = trim_adapter_history(adapter, history_length)
    else:
        adapter = adapter_module.init(
            jax.random.PRNGKey(seed + 1), jnp.zeros((1, history_length, PAIR), jnp.float32)
        )
    critic_names = ("value", "cost_value")
    values = {k: saved["params"][k] for k in critic_names}
    fixed_values = None if train_critics else tuple(to_bytes(values[k]) for k in critic_names)
    sampler_state = jax.tree_util.tree_map(
        jnp.asarray,
        from_bytes(
            reference.init_state(jax.random.PRNGKey(seed)), (teacher_run / "latest.msgpack").read_bytes()
        ).sampler_state,
    )
    adapter_tx = optax.adam(float(options.get("learning_rate", 5e-4)))
    critic_tx = optax.adam(config.learning_rate) if train_critics else None
    aopt = adapter_tx.init(adapter)
    qopt = critic_tx.init(values) if train_critics else None
    key = jax.random.PRNGKey(seed)
    theta = reference._sample_training_dynamics(sampler_state, jax.random.fold_in(key, 1))[0]
    state = env.reset(jax.random.fold_in(key, 2), theta)
    signature = dict(
        recipe=recipe,
        teacher_sha256=sha(teacher_run / "latest.msgpack"),
        adapter_initialization_sha256=sha(adapter_init) if adapter_init else None,
        adapter_initialization="checkpoint" if adapter_init else "random",
        context_proposals="continuous Uniform[-1,1]^8; no finite bank",
        frozen_sampler=frozen_source,
        track=env.track_source,
    )
    if previous_manifest is None or "train_critics" in previous_manifest:
        signature["train_critics"] = train_critics
    output.mkdir(parents=True, exist_ok=bool(resume))
    if resume:
        if previous_manifest != signature:
            raise ValueError("Student resume inputs changed")
        template = dict(
            adapter=adapter,
            values=values,
            adapter_opt=aopt,
            critic_opt=qopt,
            env_state=state,
            key=key,
            theta=theta,
            chunk=jnp.asarray(0),
        )
        previous = from_bytes(template, Path(resume).read_bytes())
        adapter, values, aopt, qopt, state, key, theta, first = [previous[k] for k in template]
        first = int(first)
    else:
        atomic(output / "recipe.json", recipe)
        atomic(output / "manifest.json", signature)
        first = 0

    def targets(rewards, baseline, bootstrap, data, cost=False):
        truncation = data.extras["state_extras"]["truncation"]
        if cost and config.cost_terminal_at_time_limit:
            truncation = jnp.zeros_like(truncation)
        discount = reference.cost_discounting if cost else config.discounting
        if options.get("critic_target", "nstep") == "nstep":
            return n_step_returns(
                rewards,
                baseline,
                bootstrap,
                data.discount,
                truncation,
                discounting=discount,
                n_steps=int(options.get("n_steps", 1024)),
            )
        if options["critic_target"] != "gae":
            raise ValueError("Student critic_target must be nstep or gae")
        return compute_gae(
            rewards,
            baseline,
            bootstrap,
            data.discount,
            truncation,
            gae_lambda=reference.cost_gae_lambda if cost else config.gae_lambda,
            discounting=discount,
        )[0]

    @jax.jit
    def collect(a, v, state, theta, key):
        actor = dict(teacher=teacher_params, adapter=a)

        def behavior(obs, key):
            return sample_action(policy, actor, obs, key)

        end, data = generate_adv_unroll(env, state, theta, behavior, key, length)
        history = data.observation["critic_history"][..., -history_length:, :].reshape(
            -1, history_length, PAIR
        )
        latent = teacher.apply(
            teacher_params, data.observation["critic_factors"], method=teacher.encode
        ).reshape(-1, teacher.context_dimension)
        arrays = dict(history=history, latent=latent)
        if train_critics:
            params = SamplerPPONetworkParams(actor, v["value"], v["cost_value"])
            reward_target = targets(
                data.reward,
                q_baseline(params, networks, data.observation),
                q_baseline(params, networks, end.obs),
                data,
            )
            cost_target = targets(
                data.extras["state_extras"]["cost"],
                q_baseline(params, networks, data.observation, cost=True),
                q_baseline(params, networks, end.obs, cost=True),
                data,
                cost=True,
            )
            features = critic_features(params, networks, data.observation, data.action)
            arrays.update(
                features=features.reshape(-1, features.shape[-1]),
                reward=reward_target.reshape(-1),
                cost=cost_target.reshape(-1),
            )
        return end, data, arrays

    @jax.jit
    def update(a, v, ao, qo, arrays, ka, kq):
        def adapter_loss(p, batch):
            return jnp.square(adapter_module.apply(p, batch["history"]) - batch["latent"]).mean()

        def critic_loss(p, batch):
            reward = networks.value_network.apply(p["value"], batch["features"])
            cost = networks.cost_value_network.apply(p["cost_value"], batch["features"])
            return 0.5 * (
                jnp.square(reward - batch["reward"]).mean() + jnp.square(cost - batch["cost"]).mean()
            )

        def optimize(p, opt, tx, loss, key):
            order = jax.random.permutation(key, len(arrays["history"])).reshape(-1, minibatch)

            def one(carry, ids):
                p, opt = carry
                batch = {k: value[ids] for k, value in arrays.items()}
                value, gradient = jax.value_and_grad(loss)(p, batch)
                delta, opt = tx.update(gradient, opt, p)
                return (optax.apply_updates(p, delta), opt), value

            (p, opt), losses = jax.lax.scan(one, (p, opt), order)
            return p, opt, losses.mean()

        a, ao, mse = optimize(a, ao, adapter_tx, adapter_loss, ka)
        qloss = None
        if train_critics:
            v, qo, qloss = optimize(v, qo, critic_tx, critic_loss, kq)
        return a, v, ao, qo, mse, qloss

    fixed = to_bytes(teacher_params)
    started = time.perf_counter()
    if count < first:
        raise ValueError("Requested Student target precedes this checkpoint")
    for chunk in range(first + 1, count + 1):
        key, dk, ck, ak, qk = jax.random.split(key, 5)
        if (chunk - 1) % refresh == 0:
            theta = reference._sample_training_dynamics(sampler_state, dk)[0]
        state = env.with_dynamics_params(state, theta)
        state, data, arrays = collect(adapter, values, state, theta, ck)
        adapter, values, aopt, qopt, mse, qloss = update(adapter, values, aopt, qopt, arrays, ak, qk)
        if not all(
            np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves((adapter, values, mse, qloss))
        ):
            raise FloatingPointError("Non-finite student update")
        metrics = dict(
            chunk=chunk,
            policy_actions=chunk * worlds * length,
            seconds=time.perf_counter() - started,
            **{
                "training/adapter/MSE": float(mse),
                "training/reward/per_action": float(data.reward.mean()),
                "training/cost/per_action": float(data.extras["state_extras"]["cost"].mean()),
            },
        )
        if qloss is not None:
            metrics["training/critic/return_MSE"] = float(qloss)
        log(output, metrics)
        if chunk % int(options.get("checkpoint_every", 16)) == 0 or chunk == count:
            durable_bytes(
                output / "latest.msgpack",
                to_bytes(
                    dict(
                        adapter=adapter,
                        values=values,
                        adapter_opt=aopt,
                        critic_opt=qopt,
                        env_state=state,
                        key=key,
                        theta=theta,
                        chunk=jnp.asarray(chunk),
                    )
                ),
            )
    if to_bytes(teacher_params) != fixed:
        raise RuntimeError("Frozen teacher changed")
    if fixed_values is not None and tuple(to_bytes(values[k]) for k in critic_names) != fixed_values:
        raise RuntimeError("Frozen Teacher critics changed")
    params = SamplerPPONetworkParams(
        dict(teacher=teacher_params, adapter=adapter), values["value"], values["cost_value"]
    )
    durable_bytes(output / "policy.msgpack", to_bytes(dict(params=params)))
    result(
        output,
        teacher_frozen=True,
        train_critics=train_critics,
        critic_source="student" if train_critics else "teacher",
        extra_critic_networks=0,
        critic_heads=2,
        adapter_loss="latent MSE",
        adapter_architecture=architecture,
        adapter_frame_widths=adapter_frame_widths(adapter),
        adapter_history_length=history_length,
        adapter_initial_history_length=initial_history_length,
        critic_history_length=HISTORY,
        training_critic_history_length=HISTORY if train_critics else None,
        checkpoint_sha256=sha(output / "latest.msgpack"),
        policy_sha256=sha(output / "policy.msgpack"),
    )
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, help="Teacher run directory")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunks", type=int)
    parser.add_argument("--resume")
    parser.add_argument("--adapter-init")
    args = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    run(
        args.teacher,
        load_config(args.config),
        args.output,
        chunks=args.chunks,
        resume=args.resume,
        adapter_init=args.adapter_init,
    )


if __name__ == "__main__":
    main()
