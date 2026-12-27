"""Distill a privileged SCARED Teacher into RMA and Direct-z FM policies."""

import argparse
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import to_bytes

import crax_scared_tasks as scenarios
from crax_icrl_tasks import make_task
from crax_scared_jax_rollout import events, make_collector
from run_crax_jax_scared import collector_args, evaluate, key, velocity_context
from icrl_bench.pipelines import dark_rma
from icrl_bench.learners.scared import model as scared_model
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha
from icrl_bench.pipelines.dark_learning import ADAPTER, LATENT
from icrl_bench.flow.adjoint import AdjointConfig


def nominal_context(params, history, _key=None):
    return jnp.tanh(ADAPTER.apply(params["adapter"], history))


def prior_context(params, history, _key):
    return jnp.broadcast_to(params["prior"], (len(history), LATENT))


def fm_context(params, history, rng, *, solver):
    nominal = nominal_context(params, history)
    condition = jnp.concatenate((history, nominal), axis=-1)

    def sample(row, sample_key):
        return dark_rma.sample_contexts(params, row, sample_key, 1, solver)[0]

    return jax.vmap(sample)(condition, jax.random.split(rng, len(history)))


def adapter_loss(params, history, teacher_context):
    return jnp.square(nominal_context(params, history) - teacher_context).mean()


def fit_flow(train, validation, params, args):
    def condition(history):
        return jnp.concatenate((history, nominal_context(params, history)), axis=-1)

    train_history, targets = map(jnp.asarray, train)
    validation_history, validation_targets = map(jnp.asarray, validation)
    encode = jax.jit(condition)
    inputs = encode(train_history)
    mean = inputs.mean(axis=0)
    scale = jnp.maximum(inputs.std(axis=0), 0.03)
    inputs = (inputs - mean) / scale
    validation_inputs = (encode(validation_history) - mean) / scale
    flow = dark_rma.init_flow(key(args.seed, 83), observation_size=0, history_size=scared_model.WIDTH)
    optimizer = optax.adam(3e-4)
    state = optimizer.init(flow)
    update = dark_rma.fit_step(optimizer, dark_rma.flow_loss)
    rng = np.random.default_rng([args.seed, 84])
    validation_loss = partial(jax.jit(dark_rma.flow_loss), condition=validation_inputs,
                              target=validation_targets, key=key(args.seed, 85))
    initial = float(validation_loss(flow))
    for index in range(args.flow_updates):
        indices = rng.integers(0, len(inputs), args.batch_size)
        flow, state, _ = update(flow, state, inputs[indices], targets[indices], key(args.seed, 86, index))
    return dict(params, flow=flow, mean=mean, scale=scale), (initial, float(validation_loss(flow)))


def adapt(task, tstate, settings, args, folder):
    encoder = velocity_context(settings.seed)
    collector = make_collector(task, encoder=settings.encoder,
                               release_velocity_boundary=settings.release_velocity_boundary,
                               context_policy=nominal_context, record_history=True)
    rng = np.random.default_rng([args.seed, 80])
    sample_rng = np.random.default_rng([args.seed, 81])
    params = {"adapter": ADAPTER.init(key(args.seed, 82), jnp.zeros(scared_model.WIDTH))}
    optimizer = optax.adam(3e-4)
    state = optimizer.init(params)
    update = dark_rma.fit_step(optimizer, adapter_loss)

    def collect(round_index):
        limits, budgets, starts = scenarios.scenarios(task, rng, args.worlds, "train", key(args.seed, 87, round_index))
        inputs = collector_args(tstate, limits, budgets, starts, key(args.seed, 88, round_index))
        frames, history = map(np.asarray, collector(*inputs, params))
        valid = events(frames).valid
        labels = np.asarray(encoder(limits))
        labels = np.broadcast_to(labels[:, None], (*valid.shape, LATENT))
        return history[valid], labels[valid]

    chunks = []
    for index in range(args.fit_rounds):
        chunks.append(collect(index))
        train = tuple(np.concatenate(parts) for parts in zip(*chunks, strict=True))
        for _ in range(args.adapter_updates):
            ids = sample_rng.integers(0, len(train[0]), args.batch_size)
            params, state, loss = update(params, state, train[0][ids], train[1][ids])
        log(folder, dict(stage="adapter", round=index + 1, train_steps=len(train[0]), train_mse=float(loss)))
    validation = collect(args.fit_rounds)
    params["prior"] = jnp.asarray(train[1].mean(axis=0))
    history, labels = map(jnp.asarray, validation)

    def action_sensitivity(history, labels, prior):
        def action(context):
            embedding = jnp.concatenate((history, context), axis=-1)
            distribution = scared_model.actor_distribution(tstate["params"], "actor", embedding, primary=True)
            return jnp.tanh(distribution[0])

        return jnp.abs(action(labels) - action(jnp.broadcast_to(prior, labels.shape))).mean()

    receipt = dict(adapter_train_steps=len(train[0]), validation_steps=len(validation[0]),
                   adapter_validation_mse=float(adapter_loss(params, history, labels)),
                   prior_validation_mse=float(jnp.square(labels - params["prior"]).mean()),
                   teacher_context_action_mae=float(jax.jit(action_sensitivity)(history, labels, params["prior"])))
    if args.flow_updates:
        params, losses = fit_flow(train, validation, params, args)
        receipt["flow_validation_mse"] = losses
        log(folder, dict(stage="flow", **receipt))
    return params, receipt


def run(args):
    source = json.loads((args.teacher / "result.json").read_text())
    config = source["config"]
    progress = source["training"]
    path = args.teacher / "policy.msgpack"
    if (not source["completed"] or not config.get("privileged_velocity_context")
            or progress["context_size"] != LATENT or sha(path) != source["policy_sha256"]):
        raise ValueError("Expected a completed privileged SCARED Teacher")
    settings = SimpleNamespace(**config)
    jax.config.update("jax_default_matmul_precision", settings.matmul_precision)
    if jax.default_backend() != "gpu" or len(jax.local_devices()) != 1:
        raise RuntimeError("Select one GPU for RMA adaptation")
    task = make_task(settings.task, settings.episodes, settings.horizon, signed_budget=True,
                     root_displacement_velocity=settings.root_displacement_velocity,
                     terminate_when_unhealthy=False if settings.disable_unhealthy_termination else None,
                     velocity_task_split=settings.velocity_task_split)
    teacher = restored(path)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    profile = {name: getattr(args, name) for name in
               ("seed", "worlds", "fit_rounds", "adapter_updates", "flow_updates", "batch_size", "ode_steps")}
    policy = args.run_dir / "adaptation.msgpack"
    receipt = args.run_dir / "training.json"
    if receipt.is_file():
        trained = json.loads(receipt.read_text())
        if (trained["settings"] != profile or trained["teacher_policy_sha256"] != source["policy_sha256"]
                or trained["adaptation_sha256"] != sha(policy)):
            raise ValueError("Existing adaptation differs from the requested profile or Teacher")
        adapted = restored(policy)
    else:
        adapted, trained = adapt(task, teacher, settings, args, args.run_dir)
        durable_bytes(policy, to_bytes(adapted))
        trained.update(settings=profile, teacher_policy_sha256=source["policy_sha256"],
                       adaptation_sha256=sha(policy), teacher_steps=progress["steps"],
                       teacher_updates=progress["updates"],
                       collected_steps=progress["steps"] + trained["adapter_train_steps"] + trained["validation_steps"])
        atomic(receipt, trained)

    methods = {"scared_fixed_context": prior_context, "scared_rma": nominal_context}
    if args.flow_updates:
        solver = AdjointConfig(steps=args.ode_steps, sigma0=dark_rma.SIGMA0)
        methods["scared_direct_z_fm1"] = partial(fm_context, solver=solver)
    scores = source["metrics"]
    for name, choose in methods.items():
        directory = args.run_dir / name
        directory.mkdir(exist_ok=True)
        collect = make_collector(task, encoder=settings.encoder, context_policy=choose,
                                 release_velocity_boundary=settings.release_velocity_boundary)
        evaluations = evaluate(task, partial(collect, conditioning=adapted), teacher, settings, directory,
                               progress, method=name)
        for cohort, values in evaluations.items():
            oracle = scores[cohort]["scared_teacher_oracle"]
            if values[name]["scenario_sha256"] != oracle["scenario_sha256"]:
                raise RuntimeError("Student and Teacher evaluation scenarios differ")
            scores[cohort].update(values)
    atomic(args.run_dir / "result.json", dict(completed=True, config=config, trained=trained, metrics=scores))
    log(args.run_dir, dict(stage="complete", steps=trained["collected_steps"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--fit-rounds", type=int, default=9)
    parser.add_argument("--adapter-updates", type=int, default=40)
    parser.add_argument("--flow-updates", type=int, default=1536)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ode-steps", type=int, default=16)
    args = parser.parse_args()
    if min(args.worlds, args.fit_rounds, args.adapter_updates, args.batch_size, args.ode_steps) < 1 or args.flow_updates < 0:
        parser.error("Adaptation requires positive collection and batch sizes")
    run(args)


if __name__ == "__main__":
    main()
