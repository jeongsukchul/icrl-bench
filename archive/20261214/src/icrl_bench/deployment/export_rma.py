"""Offline, versioned RMA racecar bundle; existing frozen exporters untouched."""

import hashlib
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import msgpack_restore

from icrl_bench.deployment.licenses import copy_licenses
from icrl_bench.rl.networks import GaussianPolicy
from icrl_bench.rma.adapter import MLPAdaptationModule

RUNTIME = Path(__file__).resolve().parent
BASE_CORE = RUNTIME / "racecar_policy_core.py"
RMA_CORE = RUNTIME / "rma_student_core.py"


def module(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def load_actor(payload, *, noise_scale=1.0):
    raw = msgpack_restore(Path(payload).read_bytes())
    if "params" in raw and "policy" in raw["params"]:
        policy = raw["params"]["policy"]
        raw = dict(adapter=policy["adapter"], teacher_policy=policy["teacher"])
    adapter = raw.get("adapter", raw.get("adaptation_module"))
    if adapter is None:
        raise ValueError(
            "A Student adapter is required; a privileged Teacher cannot be exported as a Student"
        )
    if "motor" in raw:
        motor = raw["motor"]
    elif "teacher_policy" in raw:
        motor = {"params": raw["teacher_policy"]["params"]["motor"]}
    else:
        raise ValueError("Unsupported native Student payload")
    effective = np.asarray(
        raw.get("effective_log_std", np.clip(motor["params"]["log_std"], -5, 2) + np.log(noise_scale)),
        dtype=np.float32,
    )
    if effective.shape != (2,) or not np.isfinite(effective).all():
        raise ValueError("Invalid saved action std")
    return motor, adapter, effective


def weight_arrays(motor, adapter):
    arrays = {}
    for group, variables, size, outputs in [("motor", motor, 106, 2), ("adapter", adapter, 900, 8)]:
        params = variables["params"]
        names = sorted((k for k in params if k.startswith("Dense_")), key=lambda k: int(k.split("_")[1]))
        allowed = {"log_std"} if group == "motor" else set()
        if set(params) - set(names) - allowed:
            raise ValueError("Only Dense RMA MLPs without LayerNorm/Conv are supported")
        if names != ["Dense_" + str(i) for i in range(len(names))] or not names:
            raise ValueError("Invalid Dense ordering")
        arrays[group + "_layer_count"] = np.asarray(len(names), np.int32)
        for i, name in enumerate(names):
            w = np.asarray(params[name]["kernel"], np.float32)
            b = np.asarray(params[name]["bias"], np.float32)
            if (
                w.ndim != 2
                or w.shape[0] != size
                or b.shape != (w.shape[1],)
                or not np.isfinite(w).all()
                or not np.isfinite(b).all()
            ):
                raise ValueError("Invalid RMA layer")
            arrays[group + "_kernel_" + str(i)] = w
            arrays[group + "_bias_" + str(i)] = b
            size = w.shape[1]
        if size != outputs:
            raise ValueError("Unexpected RMA output size")
    return arrays


def base_contract(wrapper):
    env = wrapper.env
    p = env.params
    ref = env.speed_reference
    if (
        wrapper.observation_size != 96
        or wrapper.base_observation_size != 16
        or wrapper.obs_delay_max_steps != 0
        or env.sensor_noise_enabled
    ):
        raise ValueError("Exporter supports the registered clean96D reference observation only")
    widths = 2 if env.sparse_width_obs else env.lookahead_n_points
    return dict(
        contract_version=2,
        observation_variant="map_speed_reference_v1",
        action_order=["steering", "speed"],
        action_params=dict(s_max=float(p.s_max), v_min=float(p.v_min), v_max=float(p.v_max)),
        physics_timestep=env.timestep,
        policy_repeat_steps=wrapper.action_repeat_steps,
        policy_hz=1 / (env.timestep * wrapper.action_repeat_steps),
        lookahead_n_points=env.lookahead_n_points,
        lookahead_ds=env.lookahead_ds,
        sparse_width_obs=env.sparse_width_obs,
        normalize_obs=env.normalize_obs,
        mask_track_obs=env.mask_track_obs,
        obs_history_len=wrapper.obs_history_len,
        deployment_obs_delay_steps=0,
        training_obs_delay_min_steps=0,
        training_obs_delay_max_steps=0,
        actor_observation_size=96,
        coordinate_origin="vehicle_cog",
        history_order="newest_to_oldest",
        beta_speed_floor=0.0,
        norm_lows=[float(p.v_min), -0.5 * float(p.v_max), -np.pi, -1.1, -5.0, -np.pi / 3, 0.0]
        + [-1.95] * env.lookahead_n_points
        + [1.2] * widths
        + [0.0, 0.0],
        norm_highs=[
            float(p.v_max),
            0.5 * float(p.v_max),
            np.pi,
            1.1,
            5.0,
            np.pi / 3,
            float(p.v_max / p.R_w * 6.4),
        ]
        + [1.95] * env.lookahead_n_points
        + [2.2] * widths
        + [float(p.v_max)] * 2,
        reference_preview_distance=ref.preview_distance,
        reference_speed_cap=ref.speed_cap,
        reference_interpolation="periodic_linear_v_squared",
    )


def verify_actor(directory, motor, adapter, *, reference_checkpoint=None):
    core = module("rma_export_runtime", RMA_CORE)
    policy = core.RMAStudentPolicy(Path(directory) / "actor.npz")
    rng = np.random.default_rng(718712)
    current = rng.uniform(-1, 1, (32, 98)).astype(np.float32)
    h = rng.uniform(-1, 1, (32, 50, 18)).astype(np.float32)
    if reference_checkpoint is not None:
        saved = msgpack_restore(Path(reference_checkpoint).read_bytes())["env_state"]
        current = np.concatenate([current, np.asarray(saved["obs"]["actor_obs"])[:, :98]])
        h = np.concatenate([h, np.asarray(saved["adaptation_history"])])
    z = MLPAdaptationModule().apply(jax.tree_util.tree_map(jnp.asarray, adapter), jnp.asarray(h))
    hidden = tuple(
        np.asarray(motor["params"][f"Dense_{i}"]["bias"]).size for i in range(len(motor["params"]) - 2)
    )
    expected = jnp.tanh(
        GaussianPolicy(2, hidden_layer_sizes=hidden).apply(
            jax.tree_util.tree_map(jnp.asarray, motor), jnp.concatenate([jnp.asarray(current), z], -1)
        )[0]
    )
    actual = policy.predict(current, h)
    error = float(np.max(np.abs(actual - np.asarray(expected))))
    if not np.allclose(actual, expected, atol=5e-5, rtol=1e-5):
        raise ValueError("Portable RMA actor/JAX disagreement")
    output = dict(
        samples=len(current),
        actor_max_error=error,
        actual_saved_histories_checked=reference_checkpoint is not None,
    )
    if reference_checkpoint is not None:
        base = module("rma_export_base_runtime", BASE_CORE)
        cfg = json.loads((Path(directory) / "base_contract.json").read_text())
        with np.load(Path(directory) / "track.npz", allow_pickle=False) as a:
            track = {k: a[k] for k in a.files}
        builder = base.ObservationBuilder(cfg, track)
        x = np.asarray(saved["env_state"]["x"])
        measured = np.column_stack(
            [
                x[:, 0],
                x[:, 1],
                x[:, 4],
                x[:, 3] * np.cos(x[:, 6]),
                x[:, 3] * np.sin(x[:, 6]),
                x[:, 5],
                0.5 * (x[:, 7] + x[:, 8]),
            ]
        )
        frame = np.asarray([builder.frame(row) for row in measured])
        expected_frame = np.asarray(saved["obs"]["actor_obs"])[:, :16]
        frame_error = float(np.max(np.abs(frame - expected_frame)))
        if not np.allclose(frame, expected_frame, atol=3e-4, rtol=1e-5):
            raise ValueError("Sensor geometry/profile/normalization mismatch: " + str(frame_error))
        output.update(actual_saved_sensor_frames_checked=len(x), sensor_frame_max_error=frame_error)
    return output


def export_rma_bundle(payload, wrapper, output, *, provenance, reference_checkpoint=None, noise_scale=1.0):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Refusing to overwrite existing RMA bundle")
    motor, adapter, std = load_actor(payload, noise_scale=noise_scale)
    weights = weight_arrays(motor, adapter)
    cfg = base_contract(wrapper)
    env = wrapper.env
    ref = env.speed_reference
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rma-export-", dir=output.parent) as temporary:
        staged = Path(temporary) / "bundle"
        staged.mkdir()
        copy_licenses(staged)
        np.savez(staged / "actor.npz", **weights)
        track = {
            name: np.asarray(getattr(env.track, name), np.float32)
            for name in ("xs", "ys", "ss", "yaws", "curvatures", "widths")
        }
        track.update(
            length=np.asarray(ref.length),
            reference_ss=np.asarray(ref.ss),
            reference_speed_squared=np.asarray(ref.speed_squared),
        )
        np.savez(staged / "track.npz", **track)
        (staged / "base_contract.json").write_text(json.dumps(cfg, indent=2) + "\n")
        shutil.copyfile(BASE_CORE, staged / "racecar_policy_core.py")
        shutil.copyfile(RMA_CORE, staged / "rma_student_core.py")
        validation = verify_actor(staged, motor, adapter, reference_checkpoint=reference_checkpoint)
        validation.update(
            real_vehicle_validated=False,
            standalone_deterministic_inference=True,
            critic_or_true_DR_required=False,
        )
        (staged / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
        (staged / "README.txt").write_text(
            "RMA MLP Student deterministic inference bundle.\n"
            "Use racecar_policy_core.ObservationBuilder with base_contract.json/track.npz for96 normalized observations.\n"
            "Use rma_student_core.load_bundle,then RMAStudentController.propose(obs96).\n"
            "Record the normalized action used in that control step with record_action(action).\n"
            "Only then feed the next observation. Reset both builders when the episode/controller resets.\n"
            "Base history is newest-first; adaptation history is oldest-first,initially zero.\n"
            "No JAX,critic,true DR parameters or encoder calls are required by these runtime files.\n"
            "This exports files only; it does not publish commands or install into the legacy ROS node.\n"
            "The legacy ROS loader must not load this new version3 contract.\n"
        )
        contract = dict(
            contract_version=3,
            observation_variant="rma_student_map_speed_reference_v1",
            raw_model_input_size=998,
            motor_input_size=106,
            current_observation_size=98,
            base_observation_size=96,
            adaptation_history_shape=[50, 18],
            adaptation_history_order="oldest_to_newest",
            base_history_order="newest_to_oldest",
            history_pair="first16 normalized base observations before action + normalized action used in that step",
            initial_history="zeros",
            initial_previous_action=[0.0, 0.0],
            effective_log_std=std.tolist(),
            runtime_action_mode="deterministic",
            action_order=cfg["action_order"],
            action_params=cfg["action_params"],
            policy_hz=cfg["policy_hz"],
            provenance=provenance,
            source_payload_sha256=hashlib.sha256(Path(payload).read_bytes()).hexdigest(),
            real_vehicle_validated=False,
            legacy_ROS_loader_compatible=False,
            sha256={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in staged.iterdir() if p.is_file()
            },
        )
        (staged / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
        core = module("rma_export_checked_runtime", RMA_CORE)
        core.load_bundle(staged)
        staged.rename(output)
    return contract
