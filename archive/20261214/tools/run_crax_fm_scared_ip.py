"""Paired HalfCheetah continuation of a frozen-Teacher FM warm start.

Both arms alternate supervised FM updates and SCARED updates. A predictor
fitted on independent training worlds contributes its marginal feedback
likelihood to FM in one arm. SCARED uses re-encoded causal replay features
and does not update the posterior. No privileged label enters the actor.
"""
import argparse
from dataclasses import asdict
from inspect import signature
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.scipy.special import logsumexp
from flax.serialization import msgpack_restore, to_bytes

import crax_multitask_posterior as posterior
import run_crax_multitask_posterior as run
from crax_native_point import configure_paper_model
from crax_scared_jax_rollout import reward_factor
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import learner as scared
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha
from icrl_bench.pipelines.dark_learning import MLP
from icrl_bench.imitation.latent_consistency import interval_consistency
from icrl_bench.context.estimators.native_direct_z import Velocity, decode, samples


ARMS = (("control", 0.0), ("interaction_predictor", 0.1))
EPISODES, HORIZON, NFE = 10, 200, 16
REPLAY_WORLDS, FM_BATCH, RL_BATCH = 20, 8, 32
PREDICTOR_WORLDS, PREDICTOR_BATCH, PREDICTOR_UPDATES = 8, 512, 256
IP_PARTICLES, IP_PREFIXES = 4, 32
IP = MLP(2)


def warm_actor(params, history_size=0):
    """Map the Teacher tanh MLP and global log std to every SCARED gamma."""
    source = params["actor"]["params"]
    weights = {}
    for index, name in enumerate(("in_layer", "layers.0")):
        layer = source[f"Dense_{index}"]
        weights[f"actor.base.{name}.weight"] = layer["kernel"].T
        weights[f"actor.base.{name}.bias"] = layer["bias"]
    if history_size:
        first = "actor.base.in_layer.weight"
        weights[first] = jnp.pad(weights[first], ((0, 0), (history_size, 0)))
    mean = source["Dense_2"]
    log_std = jnp.clip(source["log_std"], -5.0, 2.0)
    raw_std = jnp.arctanh(jnp.clip((log_std + 1.5) / 3.5, -0.9999999, 0.9999999))
    kernel = jnp.concatenate((mean["kernel"].T, jnp.zeros_like(mean["kernel"].T)))
    bias = jnp.concatenate((mean["bias"], raw_std))
    weights["actor.base.out_layer.weight"] = jnp.tile(kernel, (len(net.GAMMAS), 1))
    weights["actor.base.out_layer.bias"] = jnp.tile(bias, len(net.GAMMAS))
    return weights


def actor(params, public, code, _settings, *, history=None):
    features = jnp.concatenate((public, code), axis=-1)
    if history is not None:
        features = jnp.concatenate((history, features), axis=-1)
    return net.actor_distribution(params, "actor", features, primary=True, activation=jax.nn.tanh)


def initial_learner(protocol, settings, teacher_params, key, transformer):
    context_size = settings.public_size + settings.code_size
    if transformer:
        return scared.initial_state(
            key, protocol.frame_size + protocol.evidence_size, settings.action_size,
            context_size=context_size, initial_actor=warm_actor(teacher_params, history_size=net.WIDTH),
        )
    return scared.initial_state(
        key, settings.action_size, settings.action_size, head_input_size=context_size,
        initial_actor=warm_actor(teacher_params),
    )


def policy_for_rollout(state, transformer):
    if transformer:
        return {name: state[name] for name in ("params", "spectral", "input_norm")}
    return state["params"]


def verify_actor(params, teacher_params, settings, features, *, transformer=False):
    public, z = jnp.split(features, [settings.public_size], axis=-1)
    mu, std = teacher.action_from_code(teacher_params, public, z, settings)
    history = jnp.ones((*public.shape[:-1], net.WIDTH), dtype=public.dtype) if transformer else None
    student_mu, student_std = actor(params, public, z, settings, history=history)
    error = float(jnp.max(jnp.abs(student_mu - mu)))
    std_error = float(jnp.max(jnp.abs(student_std - std)))
    if max(error, std_error) > 2e-5:
        raise RuntimeError(f"Teacher action initialization changed: {error}, {std_error}")
    return dict(max_mean_error=error, max_log_std_error=std_error)


def record(protocol, trace, designs, teacher_params, settings):
    frames = np.asarray(trace.frames).swapaxes(0, 1)
    evidence = np.asarray(trace.evidence).swapaxes(0, 1)
    events = trace.events
    result = {k: np.asarray(getattr(events, k)).swapaxes(0, 1)
              for k in ("action", "reward", "cost", "ended", "trial_done", "valid")}
    if not result["valid"].all() or not np.all(result["ended"].sum(1) == protocol.K):
        raise RuntimeError("HalfCheetah ablation requires full fixed-length trials")
    if not np.all(result["trial_done"].sum(1) == 1) or not np.all(result["trial_done"][:, -1]):
        raise RuntimeError("Trial terminal flags are inconsistent")
    if not np.all((result["cost"] == 0) | (result["cost"] == 1)):
        raise RuntimeError("HalfCheetah interaction cost should be binary")
    labels = teacher.encode_context(teacher_params, protocol.context(designs[0]), settings)
    return dict(result, frames=frames, evidence=evidence, true_z=np.asarray(labels),
                budget=np.asarray(designs[1]))


def fit_predictor(data, public_size, seed):
    # This batch has its own rollout seed and never enters FM or SCARED replay.
    public = data["frames"][..., :public_size]
    code = np.broadcast_to(data["true_z"][:, None, :], (*public.shape[:2], data["true_z"].shape[-1]))
    x = np.concatenate((public, data["action"], code), axis=-1)
    x = jnp.asarray(x.reshape(-1, x.shape[-1]))
    reward_stats = (float(data["reward"].mean()), max(float(data["reward"].std()), .05))
    reward = jnp.asarray((data["reward"].reshape(-1) - reward_stats[0]) / reward_stats[1])
    cost = jnp.asarray(data["cost"].reshape(-1))
    params = IP.init(posterior.key(seed, 810), x[0])
    opt = optax.adam(3e-4)

    @jax.jit
    def update(params, state, key):
        indices = jax.random.randint(key, (PREDICTOR_BATCH,), 0, len(x))

        def objective(params):
            value = IP.apply(params, x[indices])
            reward_error = jnp.square(value[:, 0] - reward[indices]).mean()
            cost_error = optax.sigmoid_binary_cross_entropy(value[:, 1], cost[indices]).mean()
            return .5 * reward_error + cost_error, (reward_error, cost_error)

        (_, losses), gradients = jax.value_and_grad(objective, has_aux=True)(params)
        step, state = opt.update(gradients, state, params)
        return optax.apply_updates(params, step), state, losses

    state = opt.init(params)
    for index in range(PREDICTOR_UPDATES):
        params, state, losses = update(params, state, posterior.key(seed, 811, index))
    losses = np.asarray(losses)
    if not np.isfinite(losses).all():
        raise RuntimeError("Nonfinite interaction predictor loss")
    return params, reward_stats, dict(reward_mse=float(losses[0]), cost_bce=float(losses[1]),
                                      positive_cost_fraction=float(cost.mean()))


def predictor_check(params, reward_stats, data, public_size):
    public_action = np.concatenate((data["frames"][..., :public_size], data["action"]), axis=-1)
    target_r = (data["reward"] - reward_stats[0]) / reward_stats[1]
    result = {}
    for label, z in (("true_z", data["true_z"]), ("shifted_z", np.roll(data["true_z"], 1, axis=0))):
        repeated = np.broadcast_to(z[:, None, :], (*public_action.shape[:2], z.shape[-1]))
        out = IP.apply(params, jnp.asarray(np.concatenate((public_action, repeated), axis=-1)))
        mse = jnp.square(out[..., 0] - target_r).mean()
        bce = optax.sigmoid_binary_cross_entropy(out[..., 1], data["cost"]).mean()
        result[label] = dict(reward_mse=float(mse), cost_bce=float(bce))
    return result


def feedback_losses(params, observation_action, z, reward, cost):
    public = jnp.broadcast_to(observation_action[..., None, :], (*z.shape[:-1], observation_action.shape[-1]))
    prediction = IP.apply(params, jnp.concatenate((public, z), axis=-1))
    reward_error = jnp.square(prediction[..., 0] - reward[..., None])
    cost_error = optax.sigmoid_binary_cross_entropy(prediction[..., 1], cost[..., None])
    log_likelihood = -.5 * reward_error - cost_error
    mixture_nll = (jnp.log(z.shape[-2]) - logsumexp(log_likelihood, axis=-1)).mean()
    return mixture_nll, reward_error.mean(), cost_error.mean()


def fm_components(params, model, data, g, reward_stats, key, attention, public_size,
                  consistency_decoder=None, consistency_temperature=.02, consistency_tolerance=.01,
                  consistency_reduction="particle"):
    noise_key, time_key, index_key, particle_key = jax.random.split(key, 4)
    frames = data["frames"]
    b, t = frames.shape[:2]
    y = (data["true_z"] - model["stats"]["z_mean"]) / model["stats"]["z_std"]
    d = y.shape[-1]
    noise = jax.random.normal(noise_key, (b, t, d))
    time = jax.random.uniform(time_key, (b, t, 1))
    index = jax.random.randint(index_key, (b, IP_PREFIXES), 0, t)
    take = (jnp.arange(b)[:, None], index)
    obs_act = jnp.concatenate((frames[take][..., :public_size], data["action"][take]), axis=-1)
    reward = (data["reward"][take] - reward_stats[0]) / reward_stats[1]
    hidden = net.sequence(params["encoder"], model["spectral"], model["stats"]["norm"], frames,
                          attention=attention, rematerialize=False)
    condition = posterior.condition("fm", hidden, data["evidence"])
    target = y[:, None, :]
    interpolation = (1.0 - time) * noise + time * target
    velocity = Velocity(d).apply(params["head"], interpolation, time, condition)
    fm = jnp.square(velocity - (target - noise)).mean()
    eps = jax.random.normal(particle_key, (b, IP_PREFIXES, IP_PARTICLES, d))
    samples_std = samples(params, "fm", condition[take], eps, NFE)
    z, clipped = decode(samples_std, model["stats"])
    ip, reward_error, cost_error = feedback_losses(g, obs_act, z, reward, data["cost"][take])
    info = dict(fm=fm, ip=ip, ip_reward_mse=reward_error,
                ip_cost_bce=cost_error, clip_rate=clipped.mean(),
                sample_std=jnp.std(z, axis=-2).mean())
    if consistency_decoder is not None:
        decoder_w, decoder_b = consistency_decoder
        # The prefix's evidence describes only transitions up to t-1.
        consistent, metrics = interval_consistency(
            z @ decoder_w + decoder_b, data["evidence"][take], data["valid"][take],
            temperature=consistency_temperature, tolerance=consistency_tolerance,
            reduction=consistency_reduction,
        )
        info.update(metrics)
    return info


def fm_update(optimizer, attention, public_size, *, consistency_decoder=None,
              consistency_temperature=.02, consistency_tolerance=.01, consistency_reduction="particle"):
    @jax.jit
    def update(model, state, data, g, reward_stats, weight, key, consistency_weight=0.):
        def objective(params):
            info = fm_components(params, model, data, g, reward_stats, key, attention, public_size,
                                 consistency_decoder, consistency_temperature, consistency_tolerance,
                                 consistency_reduction)
            loss = info["fm"] + weight * info["ip"]
            if consistency_decoder is not None:
                info["consistency_loss"] = consistency_weight * info["consistency_nll"]
                loss = loss + info["consistency_loss"]
            return loss, info

        (_, info), gradients = jax.value_and_grad(objective, has_aux=True)(model["params"])
        if consistency_decoder is not None:
            info["fm_grad_norm"] = optax.global_norm(gradients)
        step, state = optimizer.update(gradients, state, model["params"])
        params = optax.apply_updates(model["params"], step)
        model = dict(model, params=params, spectral=net.advance_spectral(params["encoder"], model["spectral"]))
        return model, state, info
    return update


def fm_gradient_balance(attention, public_size, decoder, *, temperature=.02, tolerance=.01):
    """Separate gradient norms for choosing a loss scale on TRAIN replay."""
    @jax.jit
    def measure(model, data, g, reward_stats, key):
        def terms(params):
            info = fm_components(params, model, data, g, reward_stats, key, attention, public_size,
                                 decoder, temperature, tolerance)
            return jnp.stack((info["fm"], info["consistency_nll"]))
        values, pullback = jax.vjp(terms, model["params"])
        fm_grad, = pullback(jnp.array([1., 0.]))
        consistency_grad, = pullback(jnp.array([0., 1.]))
        return dict(fm=values[0], consistency=values[1],
                    fm_encoder_norm=optax.global_norm(fm_grad["encoder"]),
                    consistency_encoder_norm=optax.global_norm(consistency_grad["encoder"]),
                    fm_total_norm=optax.global_norm(fm_grad),
                    consistency_total_norm=optax.global_norm(consistency_grad))
    return measure


def featurizer(public_size):
    @jax.jit
    def encode(model, frames, evidence, key):
        hidden = net.sequence(model["params"]["encoder"], model["spectral"], model["stats"]["norm"], frames,
                              attention="xla_block")
        condition = posterior.condition("fm", hidden, evidence)
        noise = jax.random.normal(key, (*hidden.shape[:2], 1, model["stats"]["z_mean"].size))
        z = decode(samples(model["params"], "fm", condition, noise, NFE), model["stats"])[0][..., 0, :]
        return jnp.concatenate((frames[..., :public_size], z), axis=-1)
    return encode


def learner_batch(data, context, *, transformer=False):
    actions = jnp.pad(data["action"], ((0, 0), (1, 0), (0, 0)))
    features = actions
    if transformer:
        frames = posterior.scared_frame(data["frames"], data["evidence"], actions.shape[-1])
        # Replay records T pre-action frames. The synthetic last row carries a_(T-1)
        # for the critic's shifted action read. Both TD bootstraps are masked there.
        features = jnp.pad(frames, ((0, 0), (0, 1), (0, 0)))
        features = features.at[:, -1, -actions.shape[-1]:].set(actions[:, -1])
    return scared.Batch(features, data["reward"], data["cost"], data["ended"], data["trial_done"],
                        data["valid"], data["budget"], context)


def make_replay(data, encode, model, seed, *, transformer=False):
    features = []
    for start in range(0, len(data["frames"]), FM_BATCH):
        group = slice(start, start + FM_BATCH)
        features.append(encode(model, data["frames"][group], data["evidence"][group],
                               posterior.key(seed, 847, start)))
    context = jnp.pad(jnp.concatenate(features, axis=0), ((0, 0), (0, 1), (0, 0)))
    # All final transitions end trial and episode, so both TD bootstrap masks
    # are zero for the one padded next-state feature row.
    return learner_batch(data, context, transformer=transformer)


def draw_replay(stream, data, batch, seed, index):
    count = len(jax.tree.leaves(data)[0])
    ids = jax.random.randint(posterior.key(seed, stream, index), (batch,), 0, count)
    return jax.tree.map(lambda x: x[ids], data)


def finish_eval(out, protocol, settings, collect, model, state, args, *, transformer=False):
    _, probe, tau = run.dummy(settings)
    start = perf_counter()
    def rollout(designs, rng):
        policy = policy_for_rollout(state, transformer)
        return collect(model, policy, *designs, rng, None, probe, tau).events
    metrics = run.evaluation(protocol, rollout, args.eval_worlds, args.eval_seed)
    atomic(out / "evaluation.json", dict(metrics=metrics, eval_seed=args.eval_seed,
                                          eval_worlds=args.eval_worlds, seconds=perf_counter() - start))
    log(out, dict(stage="evaluated", **{
        c: {k: row[k] for k in ("trial_return", "cost", "violation", "scenario_sha256")}
        for c, row in metrics.items()
    }))
    return metrics


def checkpoint(out, model, state, fm_state, episode):
    target = out / f"round-{episode + 1:02}.msgpack"
    durable_bytes(target, to_bytes(dict(model=model, learner=state, fm_optimizer=fm_state)))
    return sha(target)


def load_warm_start(source):
    progress = run.read(source / "fm_progress.json")
    fit = run.read(source / "teacher_fit.json")
    archive = run.read(source / "archive_fit.json")
    if sha(source / "fm_learner.msgpack") != progress["checkpoint_sha256"]:
        raise RuntimeError("FM checkpoint receipt failed")
    if sha(source / "teacher.msgpack") != fit["sha256"] or fit["sha256"] != archive["teacher_sha256"]:
        raise RuntimeError("Teacher/Archive receipt failed")
    if run.read(source / "fm_config.json")["archive_sha256"] != archive["sha256"]:
        raise RuntimeError("FM checkpoint archive mismatch")
    restored_fm = msgpack_restore((source / "fm_learner.msgpack").read_bytes())["0"]
    model = jax.tree.map(jnp.asarray, restored_fm)
    return restored(source / "teacher.msgpack"), teacher.TaskSettings(**fit["settings"]), model, dict(
        env_transitions=fit["steps"] + archive["steps"],
        update_presentations=fit["sampled_transitions"] + progress["sampled_transitions"],
        fm_epoch=progress["epoch"], fm_updates=progress["updates"], fm_sha256=progress["checkpoint_sha256"],
        teacher_sha256=fit["sha256"])


def recover_preparation(out, config):
    if run.read(out / "protocol.json") != config:
        raise RuntimeError("Recovery must use the originally registered experiment")
    for name, _ in ARMS:
        metrics = out / name / "metrics.jsonl"
        if metrics.exists() and any(
            row.get("stage") != "updating_fm"
            for row in map(json.loads, metrics.read_text().splitlines())
        ):
            raise RuntimeError("Prepared recovery is restricted to runs without committed learner updates")
    receipt = run.read(out / "predictor.json")
    path = out / "predictor.msgpack"
    if sha(path) != receipt["sha256"]:
        raise RuntimeError("Prepared interaction predictor failed its hash check")
    with np.load(out / "shared_replay_round_01.npz", allow_pickle=False) as archive:
        replay = dict(archive)
    if replay["valid"].size != REPLAY_WORLDS * EPISODES * HORIZON or not replay["valid"].all():
        raise RuntimeError("Incorrect saved first replay size")
    evaluation = run.read(out / "warm_start" / "evaluation.json")
    if evaluation["eval_seed"] != config["eval_seed"] or evaluation["eval_worlds"] != config["eval_worlds"]:
        raise RuntimeError("Prepared reference evaluation protocol changed")
    log(out, dict(stage="recovered_preparation", replay_sha256=sha(out / "shared_replay_round_01.npz"),
                  predictor_sha256=receipt["sha256"]))
    return restored(path), tuple(receipt["reward_stats"]), replay, evaluation["metrics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--eval-seed", type=int, default=20269526)
    parser.add_argument("--eval-worlds", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--fm-updates", type=int, default=128)
    parser.add_argument("--scared-updates", type=int, default=968)
    parser.add_argument("--attention", choices=("xla", "cudnn"), default="cudnn")
    parser.add_argument("--scared-transformer", action="store_true",
                        help="Give the SCARED actor and critics a trainable causal history encoder alongside FM z.")
    parser.add_argument("--scared-attention", choices=("xla", "xla_block", "cudnn"), default="xla_block",
                        help="Attention kernel for the optional SCARED history encoder.")
    parser.add_argument("--resume-preparation", action="store_true",
                        help="Reuse saved predictor, first replay and warm evaluation after a startup failure.")
    args = parser.parse_args()
    if min(args.rounds, args.eval_worlds, args.fm_updates, args.scared_updates) < 1:
        parser.error("Positive round, evaluation and learner budgets are required")
    if jax.default_backend() != "gpu" or jax.local_device_count() != 1:
        raise RuntimeError("Use one idle GPU for the paired pilot")
    if "rematerialize" not in signature(net.sequence).parameters:
        raise RuntimeError("The FM ablation requires the blocked-attention implementation")

    configure_paper_model()
    jax.config.update("jax_default_matmul_precision", "highest")
    teacher_params, settings, model, inherited = load_warm_start(args.source)
    protocol = posterior.Protocol("halfcheetah", EPISODES, HORIZON)
    if settings.public_size != protocol.public_size or settings.action_size != protocol.action:
        raise RuntimeError("Teacher model dimensions differ from the enrolled HalfCheetah protocol")
    out = args.out
    out.mkdir(parents=True, exist_ok=args.resume_preparation)
    _, probe, tau = run.dummy(settings)
    transformer = args.scared_transformer
    init = initial_learner(protocol, settings, teacher_params, posterior.key(args.seed, 812), transformer)
    learner_settings = scared.Settings(action_size=protocol.action, episodes=EPISODES,
                                       reward_factor=reward_factor(protocol.task), precomputed=not transformer,
                                       context_size=settings.public_size + settings.code_size if transformer else 0,
                                       attention=args.scared_attention if transformer else "xla",
                                       tanh_actor=True, save_critic_matmuls=True, skip_inactive_cost_scorer=True)
    config = dict(task=protocol.name, episodes=EPISODES, horizon=HORIZON, nfe=NFE, seed=args.seed,
                  eval_seed=args.eval_seed, eval_worlds=args.eval_worlds, rounds=args.rounds,
                  train_worlds=REPLAY_WORLDS, betas=dict(ARMS), warm_start=inherited,
                  predictor_worlds=PREDICTOR_WORLDS, predictor_batch=PREDICTOR_BATCH,
                  predictor_updates=PREDICTOR_UPDATES, ip_particles=IP_PARTICLES, ip_prefixes=IP_PREFIXES,
                  fm_batch=FM_BATCH, scared_batch=RL_BATCH, fm_updates_per_round=args.fm_updates,
                  scared_updates_per_round=args.scared_updates, learner_settings=asdict(learner_settings),
                  fm_attention=args.attention, device=jax.devices()[0].device_kind,
                  n_new_rollout_transitions=REPLAY_WORLDS * args.rounds * protocol.T,
                  n_new_predictor_transitions=PREDICTOR_WORLDS * protocol.T,
                  update_presentations=args.rounds * protocol.T * (
                      args.fm_updates * FM_BATCH + args.scared_updates * RL_BATCH),
                  predictor_presentations=PREDICTOR_UPDATES * PREDICTOR_BATCH,
                  policy_latent_replay="re-encoded once after each round of FM updates; fixed noise per trial")
    if not args.resume_preparation:
        atomic(out / "protocol.json", config)

    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(3e-4, weight_decay=1e-5))
    update_fm = fm_update(opt, args.attention, settings.public_size)
    encode = featurizer(settings.public_size)

    @jax.jit
    def update_scared(state, batch, key):
        return scared.learner_step(state, batch, key, learner_settings, microbatch=4,
                                   normalize_final_frame=not transformer)

    collect = posterior.adapter_collector(protocol, settings, "fm", "step", 1, NFE, actor=actor,
                                         actor_history=transformer)

    def collect_train(fm_model, state, stream, worlds, index):
        designs = protocol.scenarios(args.seed, stream, worlds, "train", index)
        policy = policy_for_rollout(state, transformer)
        trace = collect(fm_model, policy, *designs, posterior.key(args.seed, stream + 1, index), None, probe, tau)
        return record(protocol, trace, designs, teacher_params, settings), run.pack_scenario(designs)

    run_start = perf_counter()
    if args.resume_preparation:
        g, reward_stats, first, anchor = recover_preparation(out, config)
    else:
        log(out, dict(stage="preparing", **inherited))
        g_data, g_design = collect_train(model, init, 813, PREDICTOR_WORLDS, 0)
        g, reward_stats, scores = fit_predictor(g_data, settings.public_size, args.seed)
        durable_bytes(out / "predictor.msgpack", to_bytes(g))
        atomic(out / "predictor.json", dict(train_design=g_design, reward_stats=reward_stats,
                                             sha256=sha(out / "predictor.msgpack"), last_batch=scores))
        first, first_design = collect_train(model, init, 815, REPLAY_WORLDS, 0)
        if first_design["sha256"] == g_design["sha256"]:
            raise RuntimeError("Shared predictor and RL trials must differ")
        warm_features = encode(model, first["frames"][:FM_BATCH], first["evidence"][:FM_BATCH],
                               posterior.key(args.seed, 847, 0))
        parity = verify_actor(init["params"], teacher_params, settings, warm_features, transformer=transformer)
        g_check = predictor_check(g, reward_stats, first, settings.public_size)
        run.save_npz(out / "shared_replay_round_01.npz", first)
        atomic(out / "shared_replay.json", dict(design=first_design, actor_parity=parity, heldout_g=g_check))
        log(out, dict(stage="shared_replay", initial_action_parity=parity, heldout_g=g_check))
        anchor = finish_eval(out / "warm_start", protocol, settings, collect, model, init, args,
                             transformer=transformer)

    start_fm_state = opt.init(model["params"])
    outcomes = {}
    for name, weight in ARMS:
        arm = out / name
        fm_model, state, fm_state = model, init, start_fm_state
        replay = [first]
        for round_index in range(args.rounds):
            start = perf_counter()
            if round_index:
                new, design = collect_train(fm_model, state, 815, REPLAY_WORLDS, round_index)
                replay.append(new)
                run.save_npz(arm / f"replay_{round_index + 1:02}.npz", new)
                atomic(arm / f"design_{round_index + 1:02}.json", design)
            raw = jax.tree.map(lambda *parts: jnp.concatenate(parts, axis=0), *replay)
            log(arm, dict(stage="updating_fm", round=round_index + 1, weight=weight,
                          env_transitions=int(raw["valid"].size)))
            fm_info = []
            for index in range(args.fm_updates):
                update_index = round_index * args.fm_updates + index
                batch = draw_replay(830, raw, FM_BATCH, args.seed, update_index)
                fm_model, fm_state, info = update_fm(fm_model, fm_state, batch, g, reward_stats,
                                                      jnp.float32(weight), posterior.key(args.seed, 831, update_index))
                fm_info.append(info)
            fm_info = dict(jax.device_get(jax.tree.map(lambda *x: jnp.stack(x).mean(), *fm_info)))
            encoded = make_replay(raw, encode, fm_model, args.seed, transformer=transformer)
            log(arm, dict(stage="updating_scared", round=round_index + 1,
                          fm_metrics={k: float(v) for k, v in fm_info.items()}))
            for index in range(args.scared_updates):
                update_index = round_index * args.scared_updates + index
                batch = draw_replay(840, encoded, RL_BATCH, args.seed, update_index)
                state, info = update_scared(state, batch, posterior.key(args.seed, 841, update_index))
                if (index + 1) % 128 == 0 or index + 1 == args.scared_updates:
                    metrics = {k: float(v) for k, v in jax.device_get(info).items()}
                    if not np.isfinite(list(metrics.values())).all():
                        raise RuntimeError("Nonfinite SCARED update")
                    log(arm, dict(stage="scared", round=round_index + 1, update=update_index + 1, **metrics))
            digest = checkpoint(arm, fm_model, state, fm_state, round_index)
            log(arm, dict(stage="round_done", round=round_index + 1, seconds=perf_counter() - start,
                          fm_updates=(round_index + 1) * args.fm_updates, checkpoint_sha256=digest))
        outcomes[name] = finish_eval(arm, protocol, settings, collect, fm_model, state, args,
                                     transformer=transformer)
    make_comparison(out, config, anchor, outcomes, perf_counter() - run_start)


def make_comparison(out, config, anchor, outcomes, elapsed):
    summary = {}
    for cohort in ("ID", "OOD"):
        rows = dict(warm_start=anchor[cohort], **{k: x[cohort] for k, x in outcomes.items()})
        hashes = {x["scenario_sha256"] for x in rows.values()}
        if len(hashes) != 1:
            raise RuntimeError("Paired evaluation scenario hashes differ")
        paired = {}
        rng = np.random.default_rng([config["eval_seed"], int(cohort == "OOD")])
        idx = rng.integers(config["eval_worlds"], size=(10000, config["eval_worlds"]))
        for metric in ("trial_return", "cost", "violation"):
            control = np.asarray(rows["control"]["by_trial"][metric])
            treatment = np.asarray(rows["interaction_predictor"]["by_trial"][metric])
            difference = treatment - control
            paired[metric] = dict(mean=float(difference.mean()),
                                  world_bootstrap_ci95=np.quantile(difference[idx].mean(1), [.025, .975]).tolist())
        summary[cohort] = dict(scenario_sha256=hashes.pop(), metrics={
            name: {m: scores[m] for m in ("trial_return", "cost", "violation", "reward_per_episode",
                                         "cost_per_episode", "violation_per_episode")}
            for name, scores in rows.items()}, paired_ip_minus_control=paired)
    atomic(out / "comparison.json", dict(completed=True, protocol=config, metrics=summary, seconds=elapsed))


if __name__ == "__main__":
    main()
