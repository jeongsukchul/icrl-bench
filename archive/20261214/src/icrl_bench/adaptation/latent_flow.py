"""Direct latent FM: collect z=stop_gradient(E_frozen(c)), then learn p(z|h,o).

This is deliberately separate from legacy fit_flow.py, which learns theta.
No encoder is applied to generated z, and no finite context bank is used.
"""

import hashlib
import time
from functools import partial
from operator import index
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import to_bytes

from icrl_bench.adaptation.collect import keep
from icrl_bench.adaptation.counterfactual import (
    BRANCH_ACTIONS,
    BRANCH_HORIZONS,
    RANK_BRANCH_HORIZONS,
    RANK_BRANCH_POLICIES,
    RANK_ENSEMBLE_POLICIES,
    RANK_SNAPSHOT_STRIDE,
    RANK_WORLD_POLICIES,
    SNAPSHOT_STRIDE,
    apply_domain_changes,
    matched_branches,
    q_rank_branches,
    rank_snapshot_pairs,
)
from icrl_bench.adaptation.critic import candidate_predictions
from icrl_bench.adaptation.functional import (
    aggregate_heads, encode, motor, nominal, scalar_cost_matrix, scalar_history_values,
)
from icrl_bench.adaptation.latent_dynamics import (
    DIAGNOSTIC_NAMES,
    HISTORY_DIAGNOSTICS,
    PAST_PAIRS,
    Particles,
    history_energy,
    motion_energy,
    observed_motion,
    score_particles,
)
from icrl_bench.adaptation.latent_dynamics import load as load_dynamics
from icrl_bench.adaptation.scenarios import make as scenarios
from icrl_bench.artifacts import durable_bytes, log, restored, result, sha
from icrl_bench.pipelines.f1tenth_config import trainer_config
from icrl_bench.env.factory import make_env
from icrl_bench.flow.adjoint import AdjointConfig, VectorField, project_box
from icrl_bench.flow.adjoint import sample_ode as sample_euler_ode
from icrl_bench.flow.integrators import sample_heun_ode
from icrl_bench.rma.adapter import adapter_architecture, adapter_frame_widths, adapter_history_length
from icrl_bench.rma.context import (
    PHYSICAL_CONTEXT_DIMENSIONS,
    centered_simplex_logits,
    project_simplex,
    read_vehicle_context_normalization,
    simnorm,
    validate_simnorm_dim,
)
from icrl_bench.rma.models import CURRENT, FRAME, HISTORY, LATENT, PAIR, RMAEnv, validate_history_length

SIGMA0 = 0.26068825889232994
Q_VETO_ENERGY_RATIO = 1.10


def condition(params, history, current, *, simnorm_dim=None):
    """Only the supplied observable history, current observations, and nominal estimate."""
    return jnp.concatenate(
        [
            history.reshape(history.shape[:-2] + (history.shape[-2] * PAIR,)),
            current,
            nominal(params, history, simnorm_dim=simnorm_dim),
        ],
        -1,
    )


def encoded_targets(params, physical_context, *, simnorm_dim=None):
    return jax.lax.stop_gradient(encode(params, physical_context, simnorm_dim=simnorm_dim))


def flow_matching_prediction(field, weights, observable_condition, target_z, key):
    """Return velocity loss and the endpoint implied by that velocity."""
    if target_z.shape[-1] != 8:
        raise ValueError("Direct-z FM targets must be encoded8D latents, not physical c")
    kn, kt = jax.random.split(key)
    source = SIGMA0 * jax.random.normal(kn, target_z.shape)
    t = jax.random.uniform(kt, target_z.shape[:-1] + (1,))
    mixed = (1 - t) * source + t * target_z
    velocity = field.apply(weights, observable_condition, mixed, t)
    return jnp.square(velocity - (target_z - source)).mean(), mixed + (1 - t) * velocity


def fm_loss(field, weights, observable_condition, target_z, key):
    return flow_matching_prediction(field, weights, observable_condition, target_z, key)[0]


def _flow_output_transform(target_space, simnorm_dim, bounded_context=True):
    if target_space == "centered_logits":
        if simnorm_dim is None:
            raise ValueError("Logit-space FM requires SimNorm targets")
        return "softmax", partial(simnorm, group_size=simnorm_dim)
    if target_space != "latent":
        raise ValueError(f"Unknown latent FM target space: {target_space}")
    if simnorm_dim is None:
        return ("box", project_box) if bounded_context else ("identity", lambda x: x)
    return "simplex_projection", partial(project_simplex, group_size=simnorm_dim)


def _load_policy(folder):
    import json

    folder = Path(folder)
    recipe = json.loads((folder / "recipe.json").read_text())
    params = restored(folder / "policy.msgpack")["params"]
    params["motor_noise_scale"] = jnp.asarray(recipe["teacher"]["noise_scale"])
    if not recipe["teacher"].get("bounded_context", True):
        params["bounded_context"] = False
    normalization = read_vehicle_context_normalization(recipe["teacher"].get("vehicle_context_normalization"))
    if normalization is not None:
        params["vehicle_context_normalization"] = dict(
            mean=jnp.asarray(normalization.mean), scale=jnp.asarray(normalization.scale)
        )
    return params, recipe


def load_student(folder):
    params, recipe = _load_policy(folder)
    adapter = params["policy"]["adapter"]
    student = recipe.get("student", {})
    steps = adapter_history_length(adapter)
    configured = validate_history_length(student.get("history_length", steps))
    if configured != steps:
        raise ValueError("Student recipe and checkpoint disagree on adapter history_length")
    architecture = adapter_architecture(adapter)
    if student.get("adapter_architecture", architecture) != architecture:
        raise ValueError("Student recipe and checkpoint disagree on adapter architecture")
    frame_widths = student.get("adapter_frame_widths")
    if frame_widths is not None and tuple(frame_widths) != adapter_frame_widths(adapter):
        raise ValueError("Student recipe and checkpoint disagree on adapter frame widths")
    return params, recipe


def environment(recipe, worlds, *, history_length=HISTORY):
    native = make_env(
        recipe,
        trainer_config(recipe),
        num_envs=worlds,
        seed=recipe["seed"],
        auto_reset=False,
    )
    rma = recipe.get("rma", {})
    return RMAEnv(
        native,
        "student",
        physical_context=rma.get("physical_context", False),
        vehicle_response_context=rma.get("vehicle_response_context", False),
        history_length=history_length,
    )


def collect(
    student,
    output,
    seed,
    *,
    worlds=256,
    horizon=6144,
    stride=32,
    repeats=2,
    record_critic_history=False,
    record_dynamics=False,
    record_vehicle_response=False,
    tiny=False,
):
    """Collect current c and frozen E(c) before each sampled action.

    Entire worlds define the held-out split. Terminal worlds never reset; the
    collector uses Uniform training DR, independently of the Teacher sampler.
    """
    params, recipe = load_student(student)
    simnorm_dim = validate_simnorm_dim(recipe["teacher"].get("simnorm_dim"), LATENT)
    cdim = params["policy"]["teacher"]["params"]["encoder"]["Dense_0"]["kernel"].shape[0]
    if record_vehicle_response:
        if cdim != PHYSICAL_CONTEXT_DIMENSIONS[1]:
            raise ValueError("Auxiliary response collection requires a c16 policy")
        recipe = dict(recipe, rma=dict(recipe["rma"], vehicle_response_context=True))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    history_length = adapter_history_length(params["policy"]["adapter"])
    env = environment(recipe, worlds, history_length=HISTORY if record_critic_history else history_length)
    frozen = to_bytes(params)
    if horizon % stride:
        raise ValueError("Collection horizon must be divisible by stride")

    @jax.jit
    def run(initial, sequence, changes, keys):
        def transition(carry, t):
            state, active = carry
            changed = active & jnp.any(changes == t, 0)
            physical = jnp.where((t >= changes[1])[:, None], sequence[2], sequence[1])
            state = jax.lax.cond(
                changed.any(),
                lambda s: keep(changed, env.with_dynamics_params(s, physical), s),
                lambda s: s,
                state,
            )
            current, history = state.obs["actor_obs"][:, :CURRENT], state.adaptation_history
            factors = env.context_factors(state)
            c = factors[..., :cdim]
            z = encoded_targets(params, c, simnorm_dim=simnorm_dim)
            observable = condition(
                params, history[..., -history_length:, :], current, simnorm_dim=simnorm_dim
            )
            mean, std = motor(params, current, observable[..., -LATENT:])
            action = jnp.tanh(
                mean + jnp.exp(std) * jax.random.normal(jax.random.fold_in(keys[5], t), mean.shape)
            )
            following, step = env.step(state, action, jax.random.fold_in(keys[4], t))
            record = (observable, c, z, active)
            if record_critic_history:
                record += (history,)
            if record_dynamics:
                next_c = env.context_factors(following)[..., :cdim]
                next_z = encoded_targets(params, next_c, simnorm_dim=simnorm_dim)
                record += (action, following.obs["actor_obs"][:, :FRAME], next_z, ~step.done.astype(bool))
            if record_vehicle_response:
                record += (factors[..., cdim:],)
            return (keep(active, following, state), active & ~step.done.astype(bool)), record

        def block(carry, b):
            first, record = transition(carry, b * stride)

            def interior(c, offset):
                following, _ = transition(c, b * stride + offset)
                return following, None

            final, _ = jax.lax.scan(interior, first, jnp.arange(1, stride))
            return final, record

        return jax.lax.scan(block, (initial, jnp.ones(worlds, bool)), jnp.arange(horizon // stride))[1]

    records, identities = [], []
    started = time.perf_counter()
    for repeat in range(repeats):
        initial, sequence, changes, keys, identity, _ = scenarios(
            env, seed + repeat, "ID", worlds=worlds, tiny=tiny
        )
        x, c, z, active, *extras = jax.device_get(run(initial, sequence, changes, keys))
        slots = np.broadcast_to(np.arange(worlds)[None], active.shape)
        sample_time = np.broadcast_to(np.arange(0, horizon, stride)[:, None], active.shape)
        rows = dict(
            condition=x[active],
            c=c[active],
            target_z=z[active],
            world=(repeat * worlds + slots[active]).astype(np.int32),
            time=sample_time[active].astype(np.int32),
            validation=(slots[active] % 4 == 0),
        )
        if record_critic_history:
            rows["critic_history"] = extras.pop(0)[active]
        if record_dynamics:
            action, next_frame, next_z, valid = extras[:4]
            rows.update(
                action=action[active],
                next_frame=next_frame[active],
                next_z=next_z[active],
                valid_transition=valid[active],
            )
        if record_vehicle_response:
            rows["vehicle_response"] = extras[-1][active]
        records.append(rows)
        identities.append(identity)
    arrays = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    assert arrays["c"].shape[1] == cdim and arrays["target_z"].shape[1] == 8
    # Independently recompute saved targets in small batches from saved raw c.
    for first in range(0, len(arrays["c"]), 2048):
        expected = encoded_targets(
            params, jnp.asarray(arrays["c"][first : first + 2048]), simnorm_dim=simnorm_dim
        )
        np.testing.assert_allclose(arrays["target_z"][first : first + 2048], expected, rtol=2e-5, atol=2e-6)
    assert frozen == to_bytes(params)
    assert all(np.isfinite(a).all() for a in arrays.values())
    train = ~arrays["validation"]
    assert train.any() and (~train).any()
    assert not set(arrays["world"][train]) & set(arrays["world"][~train])
    mean = arrays["condition"][train].mean(0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(arrays["condition"][train].std(0, dtype=np.float64), 0.01).astype(np.float32)
    np.savez_compressed(output / "pairs.npz", **arrays)
    np.savez_compressed(output / "normalization.npz", mean=mean, scale=scale)
    encoder_hash = hashlib.sha256(to_bytes(params["policy"]["teacher"]["params"]["encoder"])).hexdigest()
    result(
        output,
        rows=len(train),
        train_rows=int(train.sum()),
        validation_rows=int((~train).sum()),
        physical_context_dimension=cdim,
        latent_dimension=8,
        simnorm_dim=simnorm_dim,
        bounded_context=params.get("bounded_context", True),
        DR_dimension=8,
        target="E_frozen(c_current), stored per transition; no future state",
        target_recomputed_and_verified=True,
        encoder_frozen=True,
        encoder_sha256=encoder_hash,
        source_policy_sha256=sha(Path(student) / "policy.msgpack"),
        source_recipe_sha256=sha(Path(student) / "recipe.json"),
        condition=f"history{history_length}x{PAIR},current{CURRENT},nominal_z{LATENT}; no privileged context",
        history_length=history_length,
        critic_history_length=HISTORY if record_critic_history else None,
        records_dynamics_transitions=record_dynamics,
        records_vehicle_response=record_vehicle_response,
        condition_dimension=arrays["condition"].shape[-1],
        OOD_used_for_training=False,
        physical_training_distribution="Uniform ID box",
        world_split=True,
        paired_physical_identities=identities,
        data_sha256=sha(output / "pairs.npz"),
        seconds=time.perf_counter() - started,
    )


def fit(
    data,
    output,
    seed,
    *,
    updates=32768,
    hidden=(512, 512, 512, 512),
    batch=256,
    student=None,
    steering_coefficient=0.0,
    steering_scale=0.05,
    target_space="latent",
    validation_data=None,
):
    """Fit a flow to a frozen encoder's latents or their centered logits."""
    import json

    data, output = Path(data), Path(output)
    receipt = json.loads((data / "result.json").read_text())
    bounded_context = receipt.get("bounded_context", True)
    assert receipt["encoder_frozen"] and receipt["target_recomputed_and_verified"]
    assert sha(data / "pairs.npz") == receipt["data_sha256"]
    if not np.isfinite(steering_coefficient) or steering_coefficient < 0:
        raise ValueError("steering_coefficient must be finite and nonnegative")
    if not np.isfinite(steering_scale) or steering_scale <= 0:
        raise ValueError("steering_scale must be finite and positive")
    if steering_coefficient:
        if student is None or sha(Path(student) / "policy.msgpack") != receipt["source_policy_sha256"]:
            raise ValueError("Steering targets require the frozen Student used to form the FM condition")
        if (
            receipt.get("source_recipe_sha256")
            and sha(Path(student) / "recipe.json") != receipt["source_recipe_sha256"]
        ):
            raise ValueError("Steering targets require the collection recipe")
        frozen, _ = load_student(student)
        frozen = jax.tree_util.tree_map(jax.lax.stop_gradient, frozen)
    with np.load(data / "pairs.npz") as f:
        cond, z, held = f["condition"], f["target_z"], f["validation"]
    validation_sha = receipt["data_sha256"]
    if validation_data is None:
        ids = np.random.default_rng(seed + 7).choice(held.sum(), min(4096, int(held.sum())), replace=False)
        validation_condition, validation_z = cond[held][ids], z[held][ids]
    else:
        validation_data = Path(validation_data)
        external = json.loads((validation_data / "result.json").read_text())
        matched = (
            "source_policy_sha256",
            "source_recipe_sha256",
            "encoder_sha256",
            "history_length",
            "condition_dimension",
            "simnorm_dim",
        )
        if any(external[key] != receipt[key] for key in matched) or (
            external.get("bounded_context", True) != bounded_context
        ):
            raise ValueError("Validation labels must match the frozen policy, encoder and FM condition")
        pair_file = validation_data / "pairs.npz"
        validation_sha = sha(pair_file)
        if (
            validation_sha != external["data_sha256"]
            or validation_sha == receipt["data_sha256"]
            or set(external["paired_physical_identities"]) & set(receipt["paired_physical_identities"])
        ):
            raise ValueError("Validation must use an independently recorded dataset")
        with np.load(pair_file, allow_pickle=False) as f:
            validation_condition, validation_z = f["condition"], f["target_z"]
        if len(validation_z) != external["rows"] or len(validation_z) == 0:
            raise ValueError("Validation records disagree with the recorded dataset size")
    simnorm_dim = validate_simnorm_dim(receipt.get("simnorm_dim"), LATENT)
    transform_name, transform = _flow_output_transform(target_space, simnorm_dim, bounded_context)
    if simnorm_dim is not None:
        for targets in (z, validation_z):
            groups = targets.reshape(len(targets), LATENT // simnorm_dim, simnorm_dim)
            if not (np.isfinite(groups).all() and (groups >= 0).all() and np.allclose(groups.sum(-1), 1)):
                raise ValueError("SimNorm targets must lie on the configured group simplices")
    history_length = validate_history_length(receipt.get("history_length", HISTORY))
    history_width = history_length * PAIR
    condition_dimension = history_width + CURRENT + LATENT
    for conditions, targets in ((cond, z), (validation_condition, validation_z)):
        if conditions.shape != (len(targets), condition_dimension) or targets.shape != (len(targets), LATENT):
            raise ValueError("FM records must match the recorded history and latent dimensions")
    if steering_coefficient:
        current = cond[:, history_width : history_width + CURRENT]
        o_train = jnp.asarray(current[~held])
        o_val = jnp.asarray(validation_condition[:, history_width : history_width + CURRENT])

        @jax.jit
        def steering(o, latent):
            return jnp.tanh(motor(frozen, o, latent)[0][..., 0])

        steer_train = steering(o_train, jnp.asarray(z[~held]))
        steer_val = steering(o_val, jnp.asarray(validation_z))
    with np.load(data / "normalization.npz") as f:
        mean, scale = f["mean"], f["scale"]
        if mean.shape != (condition_dimension,) or scale.shape != mean.shape:
            raise ValueError("FM normalization must match the condition dimension")
        cond = (cond - mean) / scale
    x, zt = jnp.asarray(cond[~held]), jnp.asarray(z[~held])
    xv, zv = jnp.asarray((validation_condition - mean) / scale), jnp.asarray(validation_z)
    if target_space == "centered_logits":
        zt = centered_simplex_logits(zt, simnorm_dim)
        zv = centered_simplex_logits(zv, simnorm_dim)
    field = VectorField(hidden=tuple(hidden), dimension=8)
    weights = field.init(jax.random.PRNGKey(seed), x[:1], jnp.zeros((1, 8)), jnp.zeros((1, 1)))
    tx = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(1e-4))
    optimizer = tx.init(weights)
    output.mkdir(parents=True, exist_ok=False)
    chunk_size = min(512, updates)
    if updates < 1 or updates % chunk_size:
        raise ValueError("FM updates must be divisible by its chunk size")

    def objective(p, c, z, key, obs=None, target_steering=None):
        mse, predicted_z = flow_matching_prediction(field, p, c, z, key)
        if steering_coefficient:
            if simnorm_dim is not None:
                predicted_z = transform(predicted_z)
            action_mse = jnp.square(steering(obs, predicted_z) - target_steering).mean()
            return mse + steering_coefficient * action_mse / steering_scale**2, (mse, action_mse)
        return mse, (mse, jnp.asarray(0.0, mse.dtype))

    @jax.jit
    def chunk(p, opt, start):
        def step(carry, i):
            p, opt = carry
            ki, kl = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed + 1), i))
            ids = jax.random.randint(ki, (batch,), 0, len(x))
            obs, a = (o_train[ids], steer_train[ids]) if steering_coefficient else (None, None)
            (loss, (vel, act)), grad = jax.value_and_grad(objective, has_aux=True)(
                p, x[ids], zt[ids], kl, obs, a
            )
            change, opt = tx.update(grad, opt, p)
            return (optax.apply_updates(p, change), opt), jnp.stack([loss, vel, act])

        return jax.lax.scan(step, (p, opt), start + jnp.arange(chunk_size))

    @jax.jit
    def validate(p):
        extras = (o_val, steer_val) if steering_coefficient else (None, None)
        return objective(p, xv, zv, jax.random.PRNGKey(seed + 2), *extras)[1]

    initial_mse, initial_act = map(float, validate(weights))
    best, best_score, best_act, best_step = weights, initial_mse, initial_act, 0
    initial = best_score
    started = time.perf_counter()
    for start in range(0, updates, chunk_size):
        (weights, optimizer), losses = chunk(weights, optimizer, start)
        score, score_act = map(float, validate(weights))
        if not np.isfinite([score, score_act]).all() or not np.isfinite(np.asarray(losses)).all():
            raise FloatingPointError("Non-finite direct-z FM update")
        if score < best_score:
            best, best_score, best_act, best_step = weights, score, score_act, start + chunk_size
            durable_bytes(output / "best.msgpack", to_bytes(best))
        train_total, train_mse, train_act = map(float, losses.mean(0))
        action_metrics = (
            dict(
                training_endpoint_steering_RMSE=float(np.sqrt(train_act)),
                validation_endpoint_steering_RMSE=float(np.sqrt(score_act)),
            )
            if steering_coefficient
            else {}
        )
        log(
            output,
            dict(
                update=start + chunk_size,
                training_total_loss=train_total,
                training_FM_MSE=train_mse,
                validation_FM_MSE=score,
                selected_update=best_step,
                seconds=time.perf_counter() - started,
                **action_metrics,
            ),
        )
    durable_bytes(output / "best.msgpack", to_bytes(best))
    result(
        output,
        target=(
            "Centered log probabilities of E_frozen(c)"
            if target_space == "centered_logits"
            else "Encoded latent z8=E_frozen(c)"
        ),
        target_dimension=8,
        target_space=target_space,
        sample_output_transform=transform_name,
        simnorm_dim=simnorm_dim,
        bounded_context=bounded_context,
        physical_context_dimension=receipt["physical_context_dimension"],
        history_length=history_length,
        condition_dimension=condition_dimension,
        encoder_sha256=receipt["encoder_sha256"],
        encoder_updated=False,
        actor_updated=False,
        critic_updated=False,
        post_sampling_encoder_used=False,
        source_policy_sha256=receipt["source_policy_sha256"],
        source_recipe_sha256=receipt.get("source_recipe_sha256"),
        dataset_sha256=sha(data / "pairs.npz"),
        validation_dataset_sha256=validation_sha,
        validation_rows=len(validation_z),
        validation_split="separate" if validation_data is not None else "held-out training worlds",
        normalization_sha256=sha(data / "normalization.npz"),
        updates=updates,
        selected_update=best_step,
        initial_validation_MSE=initial,
        validation_MSE=best_score,
        checkpoint_sha256=sha(output / "best.msgpack"),
        hidden=list(hidden),
        source_scale=SIGMA0,
        seed=seed,
        steering_coefficient=steering_coefficient,
        steering_scale=steering_scale if steering_coefficient else None,
        initial_endpoint_steering_RMSE=float(np.sqrt(initial_act)) if steering_coefficient else None,
        validation_endpoint_steering_RMSE=float(np.sqrt(best_act)) if steering_coefficient else None,
        seconds=time.perf_counter() - started,
    )


def proposal_keys(key, samples):
    first = jax.random.fold_in(key, 171501)
    if samples == 1:
        return first[None]
    remaining = jax.random.split(jax.random.fold_in(first, 1), samples - 1)
    return jnp.concatenate([first[None], remaining], axis=0)


def choice_key(key, seed=None):
    choice = jax.random.fold_in(key, 172501)
    return choice if seed is None else jax.random.fold_in(choice, seed)


def evaluate(
    student,
    data,
    fitted,
    output,
    seed,
    cohort,
    method,
    *,
    worlds=128,
    horizon=6144,
    steps=64,
    ode_solver="heun",
    tiny=False,
    fm_action_samples=1,
    fm_action_selection="mean",
    fm_hold_noise=False,
    fm_noise_seed=None,
    fm_choice_seed=None,
    teacher_critic=None,
    world_flow=None,
    dynamics_model=None,
    dynamics_inverse_temperature=1.0,
    dynamics_refresh=4,
    dynamics_history_steps=None,
    dynamics_history_refresh=1,
    dynamics_history_pool=False,
    dynamics_q_selection=None,
    dynamics_q_shortlist_size=3,
    dynamics_nominal_margin=None,
    dynamics_nominal_warmup=0,
    record_counterfactuals=False,
    record_rank_branches=False,
    rank_branch_world_audit=False,
    rank_branch_teacher_ensemble=None,
    record_steering=False,
    record_episode_diagnostics=False,
):
    """Drive Teacher, Nominal Student, or latent FM on common physical scenarios.

    FM rank selection scores each action by its largest predicted cost across
    the sampled contexts. Middle chooses the lower median rank for an even count.
    A history-V Teacher ranks the sampled contexts directly by their state value.
    Random selection uses a separate key to choose uniformly from the sampled actions.
    A choice seed folds into that key and preserves the FM proposal stream.
    teacher_critic can point to the original Teacher run when evaluating a legacy Student.
    world_flow can supply an AM field for Q's world hypotheses under rank selection.
    dynamics_model enables likelihood sampling of forward-propagated FM particles.
    dynamics_history_steps selects the FM context that best explains that many past steps.
    The history selector can hold its choice and keep the best candidates at the next refresh.
    dynamics_q_selection uses a frozen Teacher Q over the lowest-error contexts and their actions.
    Veto switches from the lowest-error context to the median-Q action only when its original
    action has the highest cost and the replacement has similar dynamics error.
    Dominance selects the first similar-error context with a lower cost under every Q hypothesis.
    A nominal margin keeps the nominal adapter unless FM improves history fit by that fraction.
    During a nominal warmup, the adapter is evaluated on the current history at every step.
    Counterfactual recording uses Teacher Q only to diagnose alternate actions at fixed states.
    Rank branches replay Q-min states with one-step and repeated ranking interventions.
    The rank branch audit can vary scoring worlds and Teacher ensemble head reduction.
    """
    import json

    solvers = {"heun": sample_heun_ode, "euler": partial(sample_euler_ode, None)}
    if ode_solver not in solvers:
        raise ValueError("Direct-z evaluation supports Euler and Heun ODE solvers")
    if method not in {"teacher", "nominal", "sample", "uniform", "hardmin5", "hardmin20"}:
        raise ValueError("Unknown direct-z selection method")
    fm_action_samples = index(fm_action_samples)
    if fm_action_samples < 1:
        raise ValueError("FM evaluation requires at least one sample")
    if fm_action_selection not in {"mean", "first", "random", "min", "middle", "max"}:
        raise ValueError("FM action selection must be mean, first, random, min, middle, or max")
    rank_selection = fm_action_selection in {"min", "middle", "max"}
    random_selection = fm_action_selection == "random"
    if method != "sample" and (fm_action_samples != 1 or fm_action_selection != "mean" or fm_hold_noise):
        raise ValueError("FM sampling options apply to the sample method")
    if fm_noise_seed is not None:
        fm_noise_seed = index(fm_noise_seed)
        if method != "sample" or not 0 <= fm_noise_seed < 2**32:
            raise ValueError("An independent FM noise seed must be an unsigned 32-bit integer for sample mode")
    if fm_choice_seed is not None:
        fm_choice_seed = index(fm_choice_seed)
        if not random_selection or not 0 <= fm_choice_seed < 2**32:
            raise ValueError("An FM choice seed must be an unsigned 32-bit integer for random selection")
    if fm_action_selection != "mean" and fm_action_samples < 2:
        raise ValueError("FM candidate selection requires at least two samples")
    if world_flow is not None and not rank_selection:
        raise ValueError("A separate world flow requires FM action ranking")
    fixed_candidate_set = method in {"uniform", "hardmin5", "hardmin20"}
    history_selection = dynamics_history_steps is not None
    history_q = dynamics_q_selection is not None
    history_anchor = dynamics_nominal_margin is not None
    uses_cost_critic = fixed_candidate_set or rank_selection or history_q
    if history_anchor and (
        not history_selection or history_q or dynamics_history_pool or not 0 <= dynamics_nominal_margin < 1
    ):
        raise ValueError("A nominal margin in [0, 1) requires dynamics history selection without pool or Q")
    dynamics_nominal_warmup = index(dynamics_nominal_warmup)
    if not 0 <= dynamics_nominal_warmup < horizon or (dynamics_nominal_warmup and not history_anchor):
        raise ValueError("Nominal warmup requires an anchor and must end before the evaluation horizon")
    first_refresh = max(1, dynamics_nominal_warmup)
    if record_counterfactuals and (
        not history_selection
        or history_anchor
        or history_q
        or dynamics_history_pool
        or dynamics_history_refresh != 1
        or fm_action_samples != 4
        or teacher_critic is None
        or horizon <= SNAPSHOT_STRIDE
        or horizon % SNAPSHOT_STRIDE
    ):
        raise ValueError("Matched branches require fresh Dynamics4, Teacher Q, and full snapshot blocks")
    if record_rank_branches and (
        fm_action_selection != "min"
        or fm_action_samples != 4
        or fm_hold_noise
        or record_counterfactuals
        or horizon < RANK_BRANCH_HORIZONS[-1]
        or horizon % RANK_SNAPSHOT_STRIDE
    ):
        raise ValueError("Rank branches require fresh four-sample Q-min and full snapshot blocks")
    if (rank_branch_world_audit or rank_branch_teacher_ensemble is not None) and (
        not record_rank_branches or world_flow is not None
    ):
        raise ValueError("Rank scorer comparisons require recorded branches with shared FM as the baseline")
    if history_q:
        if dynamics_q_selection not in {"min", "middle", "veto", "dominance"}:
            raise ValueError("Dynamics shortlist Q selection must be min, middle, veto, or dominance")
        if not history_selection or teacher_critic is None:
            raise ValueError("Dynamics shortlist Q selection requires history scores and the frozen Teacher Q")
        dynamics_q_shortlist_size = index(dynamics_q_shortlist_size)
        minimum = 2 if dynamics_q_selection == "dominance" else 3
        if not minimum <= dynamics_q_shortlist_size <= fm_action_samples:
            raise ValueError(f"The Q shortlist must contain at least {minimum} and at most all FM proposals")
    dynamics_history_refresh = index(dynamics_history_refresh)
    if dynamics_history_refresh < 1:
        raise ValueError("The history selector refresh interval must be positive")
    if not history_selection and (dynamics_history_refresh != 1 or dynamics_history_pool):
        raise ValueError("Periodic selection and candidate retention require a dynamics history window")
    history_needed = 0
    if history_selection:
        if dynamics_model is None:
            raise ValueError("History-based context selection requires a fitted dynamics model")
        dynamics_history_steps = validate_history_length(dynamics_history_steps)
        history_needed = validate_history_length(dynamics_history_steps + PAST_PAIRS)
    if dynamics_model is not None:
        if method != "sample" or fm_action_selection != "mean" or fm_action_samples < 2:
            raise ValueError("Dynamics selection requires independent FM proposals with at least two particles")
        dynamics_refresh = index(dynamics_refresh)
        if (
            dynamics_refresh < 1
            or not np.isfinite(dynamics_inverse_temperature)
            or dynamics_inverse_temperature < 0
        ):
            raise ValueError(
                "Dynamics refresh must be positive and inverse temperature finite and nonnegative"
            )
    if teacher_critic is not None and not (uses_cost_critic or record_counterfactuals):
        raise ValueError("A Teacher cost critic requires an evaluation that scores candidates")
    if method == "teacher":
        params, recipe = _load_policy(student)
        params["policy"] = {"teacher": params["policy"]}
        steps_adapter = None
    else:
        params, recipe = load_student(student)
        steps_adapter = adapter_history_length(params["policy"]["adapter"])
    output = Path(output)
    simnorm_dim = validate_simnorm_dim(recipe["teacher"].get("simnorm_dim"), LATENT)
    bounded_context = params.get("bounded_context", True)
    cdim = params["policy"]["teacher"]["params"]["encoder"]["Dense_0"]["kernel"].shape[0]
    policy_sha = sha(Path(student) / "policy.msgpack")
    predictor = dynamics_receipt = None
    if dynamics_model is not None:
        predictor, dynamics_receipt = load_dynamics(
            dynamics_model,
            policy_sha,
            sha(Path(student) / "recipe.json"),
            simnorm_dim,
            bounded_context=bounded_context,
        )
    cost_parameters = cost_source = teacher_policy_sha = None
    cost_critic_mode = None
    if uses_cost_critic or record_counterfactuals:
        cost_critic_mode = recipe["teacher"].get("critic_mode", "action_q")
        if cost_critic_mode not in {"action_q", "history_v"}:
            raise ValueError("Ranking requires an action-Q or history-V critic")
        if cost_critic_mode == "history_v" and (
            fixed_candidate_set or world_flow is not None or history_q or record_counterfactuals or record_rank_branches
        ):
            raise ValueError("World-flow and action counterfactual scoring require action Q")
        cost_parameters, cost_source = params["cost_value"], "checkpoint"
        student_receipt = Path(student) / "result.json"
        if student_receipt.is_file():
            cost_source = json.loads(student_receipt.read_text()).get("critic_source", cost_source)
        if teacher_critic is not None:
            teacher_params, teacher_recipe = _load_policy(teacher_critic)
            if teacher_recipe["teacher"].get("critic_mode", "action_q") != cost_critic_mode:
                raise ValueError("The Teacher and Student must use the same critic representation")
            if to_bytes(teacher_params["policy"]) != to_bytes(params["policy"]["teacher"]):
                raise ValueError("Teacher critic must come from the Student's frozen Teacher policy")
            for key in ("simnorm_dim", "vehicle_context_normalization"):
                if teacher_recipe["teacher"].get(key) != recipe["teacher"].get(key):
                    raise ValueError(f"Teacher and Student disagree on {key}")
            if teacher_params.get("bounded_context", True) != bounded_context:
                raise ValueError("Teacher and Student disagree on latent bounds")
            cost_parameters, cost_source = teacher_params["cost_value"], "teacher"
            teacher_policy_sha = sha(Path(teacher_critic) / "policy.msgpack")
    ensemble_parameters = ensemble_sha = None
    if rank_branch_teacher_ensemble is not None:
        ensemble_folder = Path(rank_branch_teacher_ensemble)
        ensemble_receipt = json.loads((ensemble_folder / "result.json").read_text())
        ensemble_sha = sha(ensemble_folder / "best.msgpack")
        if (
            teacher_critic is None
            or ensemble_receipt["teacher_policy_sha256"] != teacher_policy_sha
            or ensemble_receipt["teacher_recipe_sha256"] != sha(Path(teacher_critic) / "recipe.json")
            or ensemble_receipt["heads"] != 8
            or ensemble_receipt["output_activation"] != "sigmoid"
            or ensemble_receipt["checkpoint_sha256"] != ensemble_sha
        ):
            raise ValueError("Ensemble heads must match this frozen Teacher and their selected checkpoint")
        ensemble_parameters = restored(ensemble_folder / "best.msgpack")
    extra_rank_policies = (
        (RANK_WORLD_POLICIES if rank_branch_world_audit else ())
        + (RANK_ENSEMBLE_POLICIES if ensemble_parameters is not None else ())
    )
    flow_history = None
    target_space = None
    world_weights = world_flow_sha = None
    if method == "teacher":
        env = environment(recipe, worlds, history_length=1)
    elif method == "nominal":
        env = environment(recipe, worlds, history_length=steps_adapter)
    else:
        if data is None or fitted is None:
            raise ValueError("FM evaluation requires the collection and fitted flow")
        data, fitted = Path(data), Path(fitted)
        receipt = json.loads((fitted / "result.json").read_text())
        assert receipt["target_dimension"] == 8 and not receipt["post_sampling_encoder_used"]
        assert receipt["physical_context_dimension"] == cdim
        target_space = receipt.get("target_space", "latent")
        assert receipt.get("simnorm_dim") == simnorm_dim
        assert receipt.get("bounded_context", True) == bounded_context
        assert receipt["source_policy_sha256"] == policy_sha
        if receipt.get("source_recipe_sha256") is not None:
            assert receipt["source_recipe_sha256"] == sha(Path(student) / "recipe.json")
        assert receipt["dataset_sha256"] == sha(data / "pairs.npz")
        assert receipt["checkpoint_sha256"] == sha(fitted / "best.msgpack")
        assert receipt["normalization_sha256"] == sha(data / "normalization.npz")
        weights = restored(fitted / "best.msgpack")
        field = VectorField(hidden=tuple(receipt["hidden"]), dimension=8)
        with np.load(data / "normalization.npz") as f:
            mean, scale = jnp.asarray(f["mean"]), jnp.asarray(f["scale"])
        flow_history = validate_history_length(receipt.get("history_length", HISTORY))
        condition_dimension = flow_history * PAIR + CURRENT + LATENT
        if flow_history < steps_adapter or mean.shape != (condition_dimension,) or scale.shape != mean.shape:
            raise ValueError("The fitted flow and Student history or condition dimensions disagree")
        if world_flow is not None:
            world_flow = Path(world_flow)
            world_receipt = json.loads((world_flow / "result.json").read_text())
            world_flow_sha = sha(world_flow / "best.msgpack")
            if (
                world_receipt["reference_sha256"] != receipt["checkpoint_sha256"]
                or world_receipt["source_policy_sha256"] != policy_sha
                or world_receipt["cost_critic_sha256"]
                != hashlib.sha256(to_bytes(cost_parameters)).hexdigest()
                or world_receipt["checkpoint_sha256"] != world_flow_sha
            ):
                raise ValueError("AM weights must match this reference FM, Student, and cost critic")
            world_weights = restored(world_flow / "best.msgpack")
        env = environment(
            recipe,
            worlds,
            history_length=HISTORY if uses_cost_critic or record_counterfactuals else max(flow_history, history_needed),
        )
    if record_rank_branches and (env.auto_reset or env.native.env.sensor_noise_enabled):
        raise ValueError("Rank branches require deterministic, no-reset simulator transitions")
    initial, sequence, changes, keys, identity, domains = scenarios(
        env, seed, cohort, worlds=worlds, tiny=tiny
    )
    if fm_noise_seed is not None:
        keys = keys.at[5].set(jax.random.PRNGKey(fm_noise_seed))
    frozen = to_bytes(params)
    ode = AdjointConfig(steps=steps, sigma0=SIGMA0)
    transform_name, transform = _flow_output_transform(target_space or "latent", simnorm_dim, bounded_context)

    def draw(field_weights, conditions, key):
        return solvers[ode_solver](
            lambda c, x, t: field.apply(field_weights, c, x, t),
            conditions,
            key,
            ode,
            project=transform,
        )

    def fm_particles(history, current, key, samples=fm_action_samples):
        observable = (
            condition(params, history[-flow_history:], current, simnorm_dim=simnorm_dim) - mean
        ) / scale
        conditions = (
            jnp.broadcast_to(observable, (20, condition_dimension)) if fixed_candidate_set else observable
        )

        draw_keys = proposal_keys(key, samples)
        if samples == 1:
            z, raw = draw(weights, conditions, draw_keys[0])
        else:
            z, raw = jax.vmap(draw, in_axes=(None, None, 0))(weights, conditions, draw_keys)
        if transform_name == "box":
            clipped = jnp.mean(jnp.abs(raw) > 1)
        elif transform_name == "simplex_projection":
            clipped = jnp.mean(jnp.abs(z - raw))
        else:
            clipped = jnp.asarray(0.0)
        return z, clipped, conditions, draw_keys

    def sampled_actions(history, current, key, samples=fm_action_samples):
        z, clipped, conditions, draw_keys = fm_particles(history, current, key, samples)
        obs = jnp.broadcast_to(current, z.shape[:-1] + (CURRENT,))
        return jnp.tanh(motor(params, obs, z)[0]), z, clipped, conditions, draw_keys

    def candidate_cost(history, current, actions, z, conditions, draw_keys):
        if cost_critic_mode == "history_v":
            return scalar_history_values(cost_parameters, current, history, z)
        contexts = (
            z
            if world_weights is None
            else jax.vmap(draw, in_axes=(None, None, 0))(world_weights, conditions, draw_keys)[0]
        )
        return scalar_cost_matrix(cost_parameters, current, history, contexts, actions).max(-1)

    def one(history, current, key):
        if method == "nominal":
            latent = nominal(params, history, simnorm_dim=simnorm_dim)
            action = jnp.tanh(motor(params, current, latent)[0])
            return action, jnp.asarray(0.0), jnp.asarray(0.0), jnp.mean(jnp.abs(latent) > 1)
        actions, z, clipped, conditions, draw_keys = sampled_actions(history, current, key)
        if not uses_cost_critic:
            if fm_action_samples > 1:
                if random_selection:
                    choice = jax.random.randint(choice_key(key, fm_choice_seed), (), 0, fm_action_samples)
                    action = actions[choice]
                elif fm_action_selection == "first":
                    action = actions[0]
                else:
                    action = actions.mean(0)
                return action, jnp.asarray(0.0), actions.std(0).mean(), clipped
            return actions, jnp.asarray(0.0), jnp.asarray(0.0), clipped
        cost = candidate_cost(history, current, actions, z, conditions, draw_keys)
        if fm_action_selection == "max":
            choice = jnp.argmax(cost)
        elif fm_action_selection == "middle":
            choice = jnp.argsort(cost, stable=True)[(fm_action_samples - 1) // 2]
        elif method == "uniform":
            choice = jax.random.randint(choice_key(key), (), 0, len(cost))
        else:
            count = 5 if method == "hardmin5" else len(cost)
            choice = jnp.argmin(cost[:count])
        return actions[choice], jnp.ptp(cost), actions.std(0).mean(), clipped

    plans = jax.vmap(one)

    def history_plan(history, current, retained, base_key, t, refresh, refresh_start, margin):
        count = fm_action_samples * (2 if dynamics_history_pool else 1) + int(history_anchor)

        def select(past, obs, prior, key):
            new, clipped, _, _ = fm_particles(past, obs, key)
            eligibility = jnp.ones(count, bool)
            latents = new
            if dynamics_history_pool:
                latents = jnp.concatenate([prior, new], axis=0)
                eligibility = (jnp.arange(count) >= fm_action_samples) | (t > 1)
            if history_anchor:
                anchor = nominal(params, past, simnorm_dim=simnorm_dim)
                latents = jnp.concatenate([new, anchor[None]], axis=0)
            energy = history_energy(predictor, past, obs, latents, dynamics_history_steps, t)
            order = jnp.argsort(jnp.where(eligibility, energy, jnp.inf), stable=True)
            ranked = latents[order]
            kept_indices = order[:fm_action_samples]
            best = energy[order[0]]
            size = eligibility.sum()
            choice = 0
            q_stats = None
            selection_stats = (0.0, 0.0)
            if history_q:
                shortlist = ranked[:dynamics_q_shortlist_size]
                obs_batch = jnp.broadcast_to(obs, (dynamics_q_shortlist_size, CURRENT))
                actions = jnp.tanh(motor(params, obs_batch, shortlist)[0])
                cost_matrix = scalar_cost_matrix(cost_parameters, obs, past, shortlist, actions)
                cost = cost_matrix.max(-1)
                if dynamics_q_selection == "dominance":
                    similar_error = energy[order[:dynamics_q_shortlist_size]] <= Q_VETO_ENERGY_RATIO * best
                    preferred = similar_error & jnp.all(cost_matrix < cost_matrix[0], axis=-1)
                    # Ties in argmax retain the first dynamics rank, including when no candidate qualifies.
                    choice = jnp.argmax(preferred)
                elif dynamics_q_selection == "min":
                    choice = jnp.argmin(cost)
                else:
                    middle = jnp.argsort(cost, stable=True)[(dynamics_q_shortlist_size - 1) // 2]
                    if dynamics_q_selection == "middle":
                        choice = middle
                    else:
                        similar_error = energy[order[middle]] <= Q_VETO_ENERGY_RATIO * best
                        choice = jnp.where((cost[0] > cost[1:].max()) & similar_error, middle, 0)
                action = actions[choice]
                q_stats = jnp.stack(
                    [
                        choice != 0,
                        energy[order[choice]] - best,
                        cost[0] - cost[choice],
                        jnp.ptp(cost),
                        actions.std(0).mean(),
                    ]
                )
                # Keep the chosen context first for the hold action and prediction diagnostics.
                ranked = ranked.at[0].set(ranked[choice]).at[choice].set(ranked[0])
            else:
                if history_anchor:
                    nominal_rank = jnp.argmax(order == fm_action_samples)
                    fm_rank = jnp.where(nominal_rank == 0, 1, 0)
                    nominal_error, fm_error = energy[-1], energy[order[fm_rank]]
                    use_fm = fm_error < (1 - margin) * nominal_error
                    choice = jnp.where(use_fm, fm_rank, nominal_rank)
                    selection_stats = (
                        ~use_fm,
                        (nominal_error - fm_error) / jnp.maximum(nominal_error, 1e-6),
                    )
                    ranked = ranked.at[0].set(ranked[choice]).at[choice].set(ranked[0])
                action = jnp.tanh(motor(params, obs, ranked[0])[0])
            if dynamics_history_pool:
                selection_stats = ((kept_indices < fm_action_samples).sum(), order[choice] < fm_action_samples)
            history_stats = jnp.stack(
                [
                    best,
                    jnp.where(eligibility, energy, 0.0).sum() / size,
                    energy[order[1]] - best,
                    *selection_stats,
                ]
            )
            predictions, _ = predictor.predict(past, obs, action, ranked)
            return action, clipped, history_stats, predictions, size, ranked[:fm_action_samples], q_stats

        def propose():
            key = jax.random.fold_in(base_key, 0 if fm_hold_noise else t)
            return jax.vmap(select)(history, current, retained, jax.random.split(key, worlds))

        def hold():
            latent = jax.lax.cond(
                t >= refresh_start,
                lambda: retained[:, 0],
                lambda: nominal(params, history, simnorm_dim=simnorm_dim),
            )
            return (
                jnp.tanh(motor(params, current, latent)[0]),
                jnp.zeros(worlds),
                jnp.zeros((worlds, 5)),
                jnp.zeros((worlds, count, *predictor.residual_scale.shape)),
                jnp.ones(worlds, jnp.int32),
                retained,
                jnp.zeros((worlds, 5)) if history_q else None,
            )

        return jax.lax.cond(refresh, propose, hold)

    def dynamics_plan(history, current, particles, proposal_keys, t, inverse_temperature):
        count = 1 + (t - 1) % dynamics_refresh
        z, error, diagnostics = jax.lax.cond(
            t > 0,
            lambda: jax.vmap(
                lambda p, o, k: score_particles(
                    predictor, p, o, count, jax.random.fold_in(k, 173501), inverse_temperature
                )
            )(particles, current, proposal_keys),
            lambda: (
                nominal(params, history, simnorm_dim=simnorm_dim),
                particles.error_sum,
                jnp.zeros((worlds, len(DIAGNOSTIC_NAMES))),
            ),
        )
        action = jnp.tanh(motor(params, current, z)[0])

        def refresh():
            latents, clipped, _, _ = jax.vmap(fm_particles)(history, current, proposal_keys)
            return latents, clipped, jnp.zeros_like(error)

        latents, clipped, updated_error = jax.lax.cond(
            t % dynamics_refresh == 0,
            refresh,
            lambda: (particles.latents, jnp.zeros(worlds), error),
        )
        prediction, next_z = jax.vmap(predictor.predict)(history, current, action, latents)
        return action, clipped, Particles(next_z, prediction, updated_error), diagnostics

    def drive(initial, sequence, changes, keys, inverse_temperature, margin, warmup_end):
        refresh_start = 1 if warmup_end is None else warmup_end

        def step(carry, t):
            state, active, selector_state = carry
            state = apply_domain_changes(env, state, active, sequence, changes, t)
            current = state.obs["actor_obs"][:, :CURRENT]
            if method == "teacher":
                latent = encoded_targets(params, env.context_factors(state), simnorm_dim=simnorm_dim)
                action = jnp.tanh(motor(params, current, latent)[0])
                cost_range = action_std = clipped = jnp.zeros(worlds)
            elif history_selection:
                refresh = (t >= refresh_start) & ((t - refresh_start) % dynamics_history_refresh == 0)
                action, clipped, history_stats, predictions, candidate_size, retained, q_stats = history_plan(
                    state.adaptation_history, current, selector_state, keys[5], t, refresh, refresh_start, margin
                )
                context_switch = jnp.any(retained[:, 0] != selector_state[:, 0], axis=-1)
                selector_state = retained
                if history_q:
                    cost_range, action_std = q_stats[:, 3], q_stats[:, 4]
                else:
                    cost_range = action_std = jnp.zeros(worlds)
            elif predictor is not None:
                action, clipped, selector_state, dynamics_stats = dynamics_plan(
                    state.adaptation_history,
                    current,
                    selector_state,
                    jax.random.split(jax.random.fold_in(keys[5], t), worlds),
                    t,
                    inverse_temperature,
                )
                cost_range = action_std = jnp.zeros(worlds)
            else:
                action, cost_range, action_std, clipped = plans(
                    state.adaptation_history,
                    current,
                    jax.random.split(jax.random.fold_in(keys[5], 0 if fm_hold_noise else t), worlds),
                )
            expected = jnp.where(
                (t >= changes[1])[:, None],
                sequence[2],
                jnp.where((t >= changes[0])[:, None], sequence[1], sequence[0]),
            )
            error = jnp.max(jnp.where(active[:, None], jnp.abs(state.dynamics_params - expected), 0.0))
            outside = jnp.any(jnp.abs(env.normalize_parameters(state.dynamics_params)) > 1 + 1e-5, -1)
            following, out = env.step(state, action, jax.random.fold_in(keys[4], t))
            raw = dict(
                active=active,
                reward=jnp.where(active, out.reward, 0.0),
                collision=active & (out.metrics["collision_cost"] > 0),
                cost_range=cost_range,
                action_std=action_std,
                clipped=clipped,
                truncated=active & out.metrics["truncated"].astype(bool),
                assignment_error=error,
                actual_OOD=outside,
            )
            if record_steering:
                raw["steering_delta"] = jnp.abs(action[..., 0] - state.previous_action[..., 0])
            if record_episode_diagnostics:
                raw["action_delta"] = jnp.abs(action - state.previous_action)
            if history_selection:

                def observation_stats():
                    observed = observed_motion(following.obs["actor_obs"])
                    error = motion_energy(predictions, observed[:, None, :], predictor.residual_scale)
                    valid = jnp.arange(error.shape[-1]) < candidate_size[:, None]
                    mean_error = jnp.where(valid, error, 0.0).sum(-1) / candidate_size
                    return jnp.concatenate([history_stats[:, :3], error[:, :1], mean_error[:, None]], axis=-1)

                dynamics_stats = jax.lax.cond(
                    refresh, observation_stats, lambda: jnp.zeros((worlds, len(HISTORY_DIAGNOSTICS)))
                )
                raw["context_switch"] = context_switch
                if dynamics_history_pool:
                    raw["pool_reuse"] = history_stats[:, 3:]
                if history_anchor:
                    raw["anchor_stats"] = history_stats[:, 3:]
                if history_q:
                    raw["dynamics_q_stats"] = q_stats[:, :3]
                if record_counterfactuals:
                    raw["selected_action"] = action
                    raw["selected_context"] = retained[:, 0]
            if predictor is not None:
                raw["dynamics_stats"] = dynamics_stats
            return (keep(active, following, state), active & ~out.done.astype(bool), selector_state), raw

        selector_state = None
        if history_selection:
            selector_state = jnp.zeros((worlds, fm_action_samples, LATENT))
        elif predictor is not None:
            shape = (worlds, fm_action_samples)
            selector_state = Particles(
                jnp.zeros(shape + (LATENT,)),
                jnp.zeros(shape + predictor.residual_scale.shape),
                jnp.zeros(shape),
            )
        carry = (initial, jnp.ones(worlds, bool), selector_state)
        times = jnp.arange(horizon)
        if record_counterfactuals or record_rank_branches:
            stride = RANK_SNAPSHOT_STRIDE if record_rank_branches else SNAPSHOT_STRIDE

            def block(before, times):
                after, trace = jax.lax.scan(step, before, times)
                snapshot = before[:2]
                if record_counterfactuals:
                    selection = trace.pop("selected_action")[0], trace.pop("selected_context")[0]
                    snapshot = (snapshot, selection)
                return after, (trace, snapshot)

            _, (trace, snapshots) = jax.lax.scan(block, carry, times.reshape(-1, stride))
            trace = jax.tree.map(lambda x: x.reshape((horizon,) + x.shape[2:]), trace)
            if record_counterfactuals:
                snapshots = jax.tree.map(lambda x: x[1:], snapshots)
            return trace, snapshots
        return jax.lax.scan(step, carry, times)[1], None

    def probe(snapshots, sequence, changes, keys):
        def nominal_action(state):
            z = nominal(params, state.adaptation_history, simnorm_dim=simnorm_dim)
            return jnp.tanh(motor(params, state.obs["actor_obs"][:, :CURRENT], z)[0])

        def candidates(state, t, selection):
            def one_state(past, obs, key, action_d4, z_d4):
                z, _, _, _ = fm_particles(past, obs, key, samples=8)
                energy = history_energy(predictor, past, obs, z, dynamics_history_steps, t)
                shortlist = jnp.argsort(energy, stable=True)[:3]
                alternatives = jnp.concatenate([nominal(params, past, simnorm_dim=simnorm_dim)[None], z[shortlist]])
                actions = jnp.tanh(motor(params, jnp.broadcast_to(obs, (4, CURRENT)), alternatives)[0])
                actions = jnp.concatenate([actions, action_d4[None]], axis=0)
                costs = scalar_cost_matrix(cost_parameters, obs, past, z[shortlist], actions).max(-1)
                q_middle = jnp.argsort(costs[1:4], stable=True)[1] + 1
                order = jnp.stack([0, 4, q_middle])
                errors = history_energy(predictor, past, obs, jnp.stack([alternatives[0], z_d4]), dynamics_history_steps, t)
                return actions[order], jnp.concatenate([errors, energy[shortlist[q_middle - 1]][None]]), costs[order]

            key = jax.random.fold_in(keys[5], 0 if fm_hold_noise else t)
            return jax.vmap(one_state)(
                state.adaptation_history,
                state.obs["actor_obs"][:, :CURRENT],
                jax.random.split(key, worlds),
                *selection,
            )

        times = jnp.arange(SNAPSHOT_STRIDE, horizon, SNAPSHOT_STRIDE)
        return matched_branches(env, snapshots, times, sequence, changes, keys[4], candidates, nominal_action)

    def verify_ranks(state, active, starts, proposal_keys, branch_sequence, branch_changes):
        def ranked_one(history, current, key, true_context, scorer):
            actions, z, _, conditions, draw_keys = sampled_actions(history, current, key)

            def scalar(worlds):
                return scalar_cost_matrix(cost_parameters, current, history, worlds, actions)

            def independent_worlds():
                keys = jax.random.split(jax.random.fold_in(key, 175501), fm_action_samples)
                return jax.vmap(draw, in_axes=(None, None, 0))(weights, conditions, keys)[0]

            def ensemble_score(reduction):
                heads = candidate_predictions(ensemble_parameters, current, history, z, actions)
                return aggregate_heads(heads, reduction).max(-1)

            scorers = (lambda: candidate_cost(history, current, actions, z, conditions, draw_keys),)
            if rank_branch_world_audit:
                scorers += (
                    lambda: scalar(z).mean(-1),
                    lambda: scalar(independent_worlds()).max(-1),
                    lambda: scalar(true_context[None])[:, 0],
                )
            if ensemble_parameters is not None:
                scorers += (lambda: ensemble_score("min"), lambda: ensemble_score("mean"))
            return actions, jax.lax.switch(scorer, scorers)

        def ranked(state, keys, scorer):
            true_context = (
                encoded_targets(params, env.context_factors(state), simnorm_dim=simnorm_dim)
                if rank_branch_world_audit else jnp.zeros((worlds, LATENT))
            )
            return jax.vmap(ranked_one, in_axes=(0, 0, 0, 0, None))(
                state.adaptation_history, state.obs["actor_obs"][:, :CURRENT], keys, true_context, scorer,
            )

        def fm1(state, keys):
            def first(history, current, key):
                return sampled_actions(history, current, key, 1)[0]

            return jax.vmap(first)(state.adaptation_history, state.obs["actor_obs"][:, :CURRENT], keys)

        return q_rank_branches(
            env, state, active, starts, proposal_keys, branch_sequence, branch_changes, ranked, fm1,
            extra_scorers=len(extra_rank_policies),
        )

    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    # Scenario arrays are inputs so the same compiled rollout can serve different evaluation seeds.
    temperature = None if predictor is None else jnp.asarray(dynamics_inverse_temperature, jnp.float32)
    margin = jnp.asarray(dynamics_nominal_margin, jnp.float32) if history_anchor else None
    warmup_end = jnp.asarray(first_refresh, jnp.int32) if history_anchor else None
    rollout, snapshots = jax.jit(drive)(initial, sequence, changes, keys, temperature, margin, warmup_end)
    raw = jax.device_get(rollout)
    assert all(np.isfinite(a).all() for a in raw.values())
    active = raw["active"]
    assert raw["assignment_error"].max() == 0
    assert (raw["actual_OOD"][active] if cohort == "OOD" else ~raw["actual_OOD"][active]).all()
    collided = raw["collision"].any(0)
    assert (active[:, ~collided].sum(0) == horizon).all()
    assert not (raw["truncated"][:-1] & ~collided[None]).any()
    assert frozen == to_bytes(params)
    branch_report = {}
    if record_counterfactuals:
        rollout_seconds = time.perf_counter() - started
        branches = jax.device_get(jax.jit(probe)(snapshots, sequence, changes, keys))
        times = np.arange(SNAPSHOT_STRIDE, horizon, SNAPSHOT_STRIDE)
        np.testing.assert_array_equal(branches["active"], active[times])
        assert all(np.isfinite(a).all() for a in branches.values())
        assert not (branches["collided"][..., 0] & ~branches["collided"][..., 1]).any()
        np.savez_compressed(output / "counterfactuals.npz", snapshot_step=times, **branches)
        branch_report["counterfactual"] = dict(
            actions=BRANCH_ACTIONS,
            horizons=BRANCH_HORIZONS,
            snapshot_stride=SNAPSHOT_STRIDE,
            source_selector="dynamics4",
            active_snapshots=int(branches["active"].sum()),
            teacher_policy_sha256=teacher_policy_sha,
            cost_critic_sha256=hashlib.sha256(to_bytes(cost_parameters)).hexdigest(),
            rollout_seconds=rollout_seconds,
            branch_seconds=time.perf_counter() - started - rollout_seconds,
        )
    if record_rank_branches:
        source_hits = np.where(collided, raw["collision"].argmax(0), -1)
        selected = rank_snapshot_pairs(source_hits, horizon, seed)
        starts, lanes = selected["start_step"], selected["source_lane"]
        block_states, block_active = snapshots
        expected = selected["source_first_collision_step"] - starts
        expected = np.where((expected >= 0) & (expected < RANK_BRANCH_HORIZONS[-1]), expected, -1)
        selected["expected_replay_collision_step"] = expected
        branches = {}
        if len(starts):
            np.testing.assert_array_equal(raw["active"][starts, lanes], True)
            key_schedule = jax.jit(jax.vmap(
                lambda t: jax.random.split(jax.random.fold_in(keys[5], t), worlds)
            ))(jnp.arange(horizon))
            branch_batches = []
            compiled = jax.jit(verify_ranks)
            for lo in range(0, len(starts), worlds):
                count = min(worlds, len(starts) - lo)
                batch = np.pad(np.arange(lo, lo + count), (0, worlds - count), mode="edge")
                times, lane = starts[batch], lanes[batch]
                indices = times // RANK_SNAPSHOT_STRIDE
                state = jax.tree.map(lambda x: x[indices, lane], block_states)
                alive = block_active[indices, lane] & (jnp.arange(worlds) < count)
                key_times = jnp.arange(RANK_BRANCH_HORIZONS[-1])[:, None] + times
                result_batch = compiled(state, alive, times, key_schedule[key_times, lane], sequence[:, lane], changes[:, lane])
                branch_batches.append(jax.tree.map(lambda x: np.asarray(x[:count]), result_batch))
            branches = jax.tree.map(lambda *batches: np.concatenate(batches), *branch_batches)
            assert all(np.isfinite(a).all() for a in branches.values())
        replay_index = RANK_BRANCH_POLICIES.index("q_min_repeated")
        replayed = branches["first_collision_step"][:, replay_index] if branches else expected
        np.savez_compressed(output / "rank_branches.npz", **selected, **branches)
        branch_report["rank_branches"] = dict(
            policies=RANK_BRANCH_POLICIES + extra_rank_policies,
            horizons=RANK_BRANCH_HORIZONS,
            snapshot_stride=RANK_SNAPSHOT_STRIDE,
            snapshots=len(starts),
            near_collision_snapshots=int(selected["near_collision"].sum()),
            replay_collision_disagreements=int(np.count_nonzero((replayed >= 0) != (expected >= 0))),
            replay_time_disagreements=int(np.count_nonzero(replayed != expected)),
            true_context_diagnostic=rank_branch_world_audit,
            ensemble_heads=8 if ensemble_parameters is not None else 0,
            ensemble_checkpoint_sha256=ensemble_sha,
        )
    steering = {}
    if record_steering:
        window = slice(1, min(horizon, 512))
        steering = dict(early_steering_delta=raw["steering_delta"][window], early_active=active[window])
    times = np.arange(horizon)
    refresh = (times >= first_refresh) & ((times - first_refresh) % dynamics_history_refresh == 0)
    episode_diagnostics = {}
    if record_episode_diagnostics:
        deltas = raw["action_delta"]
        active_steps = active.sum(0)
        episode_diagnostics = dict(
            first_collision_step=np.where(collided, raw["collision"].argmax(0), -1),
            active_steps=active_steps,
            action_delta_sum=np.where(active[1:, :, None], deltas[1:], 0.0).sum(0),
        )
        if history_anchor:
            last_refresh = np.maximum.accumulate(np.where(refresh, times, 0))
            fm = active & (last_refresh[:, None] > 0) & (raw["anchor_stats"][last_refresh, :, 0] == 0)
            first_fm = np.where(fm.any(0), fm.argmax(0), -1)
            handoff = min(first_refresh, horizon - 1)
            handoff_active = active[handoff] & (first_refresh < horizon)
            episode_diagnostics.update(
                fm_selected_steps=fm.sum(0),
                first_fm_step=first_fm,
                source_switches=(active[1:] & (fm[1:] != fm[:-1])).sum(0),
                handoff_active=handoff_active,
                handoff_action_delta=np.where(handoff_active[:, None], deltas[handoff], 0.0),
            )
    dynamics_report, clipped = {}, raw["clipped"][active]
    if history_selection:
        refresh_mask = refresh[:, None] & active
        assert not (raw["context_switch"] & ~refresh_mask & active).any()
        scored = raw["dynamics_stats"][refresh_mask & ~raw["collision"] & ~raw["truncated"]]
        clipped = raw["clipped"][refresh_mask]
        dynamics_report = dict(
            dynamics_selection="history_shortlist_q" if history_q else "history_argmin",
            dynamics_history_steps=dynamics_history_steps,
            dynamics_context_fixed_over_history=True,
            dynamics_refresh=dynamics_history_refresh,
            dynamics_pool_size=fm_action_samples if dynamics_history_pool else 0,
            dynamics_context_switches_per_1000_steps=float(1000 * raw["context_switch"][active].mean()),
        )
        if history_anchor:
            stats = raw["anchor_stats"][refresh_mask]
            fraction_nominal, relative_gain = stats.mean(0).tolist() if len(stats) else (0.0, 0.0)
            dynamics_report.update(
                dynamics_selection="history_nominal_anchor",
                dynamics_nominal_margin=dynamics_nominal_margin,
                dynamics_nominal_warmup=dynamics_nominal_warmup,
                dynamics_nominal_fraction=fraction_nominal,
                dynamics_fm_mean_relative_energy_gain=relative_gain,
            )
        if dynamics_history_pool:
            reuse = raw["pool_reuse"][refresh_mask & (np.arange(horizon)[:, None] > 1)]
            if len(reuse):
                kept, chosen = map(float, reuse.mean(0))
                dynamics_report.update(
                    dynamics_pool_mean_reused_candidates=kept,
                    dynamics_pool_fraction_winner_reused=chosen,
                )
        if history_q:
            stats = raw["dynamics_q_stats"][refresh_mask]
            changed, energy_increase, cost_decrease = stats.mean(0).tolist() if len(stats) else (0.0, 0.0, 0.0)
            dynamics_report.update(
                dynamics_q_selection=dynamics_q_selection,
                dynamics_q_shortlist_size=dynamics_q_shortlist_size,
                dynamics_q_diagnostics=dict(
                    fraction_changed=changed,
                    mean_history_energy_increase=energy_increase,
                    mean_predicted_cost_decrease=cost_decrease,
                ),
            )
            if dynamics_q_selection in {"veto", "dominance"}:
                dynamics_report[f"dynamics_q_{dynamics_q_selection}_energy_ratio"] = Q_VETO_ENERGY_RATIO
        diagnostics = HISTORY_DIAGNOSTICS
    elif predictor is not None:
        scored = raw["dynamics_stats"][1:][active[1:]]
        clipped = raw["clipped"][::dynamics_refresh][active[::dynamics_refresh]]
        dynamics_report = dict(
            dynamics_inverse_temperature=dynamics_inverse_temperature,
            dynamics_refresh=dynamics_refresh,
        )
        diagnostics = DIAGNOSTIC_NAMES
    if predictor is not None:
        dynamics_report.update(
            dynamics_model_sha256=dynamics_receipt["checkpoint_sha256"],
            dynamics_reference_fm_sha256=receipt["checkpoint_sha256"],
            dynamics_diagnostics=dict(zip(diagnostics, map(float, scored.mean(0)))) if len(scored) else {},
        )
        if not len(clipped):
            clipped = np.zeros(1)
    # Retain per-world outcomes, rather than all large per-step latent tensors.
    np.savez_compressed(
        output / "outcomes.npz",
        collided=collided,
        returns=raw["reward"].sum(0),
        physical_sequence=np.asarray(sequence),
        change_times=np.asarray(changes),
        **steering,
        **episode_diagnostics,
    )
    result(
        output,
        method=method,
        cohort=cohort,
        seed=seed,
        worlds=worlds,
        horizon=horizon,
        physical_context_dimension=cdim,
        latent_dimension=8,
        simnorm_dim=simnorm_dim,
        bounded_context=bounded_context,
        adapter_architecture=adapter_architecture(params["policy"]["adapter"]) if steps_adapter else None,
        adapter_frame_widths=adapter_frame_widths(params["policy"]["adapter"]) if steps_adapter else None,
        adapter_history_length=steps_adapter,
        rollout_history_length=env.history_length,
        flow_history_length=flow_history,
        flow_target_space=target_space,
        fm_checkpoint_sha256=receipt["checkpoint_sha256"] if flow_history is not None else None,
        sample_output_transform=transform_name if flow_history is not None else None,
        ode_steps=steps if flow_history is not None else None,
        ode_solver=ode_solver if flow_history is not None else None,
        ode_nfe=steps * (2 if ode_solver == "heun" else 1) if flow_history is not None else None,
        fm_hold_noise=fm_hold_noise,
        fm_noise_seed=fm_noise_seed,
        fm_choice_seed=fm_choice_seed,
        fm_action_samples=fm_action_samples,
        fm_action_selection=fm_action_selection if method == "sample" else None,
        records_episode_diagnostics=record_episode_diagnostics,
        collision_events=int(collided.sum()),
        collision_percent=float(100 * collided.mean()),
        mean_Return=float(raw["reward"].sum(0, dtype=np.float64).mean()),
        predicted_cost_range=float(raw["cost_range"][active].mean()),
        action_std=float(raw["action_std"][active].mean()),
        outside_box_fraction=float(clipped.mean()) if simnorm_dim is None and bounded_context else None,
        simplex_projection_mean_absolute_adjustment=(
            float(clipped.mean())
            if transform_name == "simplex_projection" and flow_history is not None
            else None
        ),
        uses_cost_critic=uses_cost_critic,
        cost_critic_mode=cost_critic_mode,
        cost_critic_source=cost_source if uses_cost_critic else None,
        cost_critic_sha256=hashlib.sha256(to_bytes(cost_parameters)).hexdigest()
        if uses_cost_critic
        else None,
        world_hypothesis_source=("am" if world_weights is not None else "fm")
        if uses_cost_critic and cost_critic_mode == "action_q" else None,
        world_flow_sha256=world_flow_sha,
        teacher_critic_policy_sha256=teacher_policy_sha if uses_cost_critic else None,
        world_reduction=("all" if dynamics_q_selection == "dominance" else "max")
        if uses_cost_critic and cost_critic_mode == "action_q" else None,
        critic_heads=int(uses_cost_critic),
        extra_critic_networks=0,
        source_policy_sha256=policy_sha,
        physical_draws_identity=identity,
        domain_sampling=domains,
        selector_receives_true_context=(method == "teacher"),
        generated_latent_encoded_again=False,
        bank_used=False,
        seconds=time.perf_counter() - started,
        **dynamics_report,
        **branch_report,
    )
