"""Compare existing DR ranges on CircleDrift with the same nominal-model MPPI."""

import argparse
import math
import shutil
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.artifacts import atomic, sha
from icrl_bench.pipelines.f1tenth_config import load_config
from icrl_bench.env import EnvState, JaxRaceEnv, JaxTrack
from icrl_bench.env.domain import make_domain_spec, params_from_vector
from icrl_bench.env.parameters import load_params
from icrl_bench.env.track import resolve_track_path
from icrl_bench.controllers.mppi import Circle, CircleMPPI

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs/base.yaml"
TEACHER = ROOT / "configs/teacher.yaml"
REPORTS = ROOT / "runs/RMA_original_DR_20261123/reports"
DR115 = REPORTS / "dr115_id_protocol_20261125.json"
DR120 = ROOT / "runs/RMA_DR12_20261119/reports/protocol.json"
LABELS = {
    "original": "Original DR",
    "dr115": "DR 1.15 (current ID)",
    "dr120": "DR 1.20 (earlier)",
    "teacher": "Teacher default",
    "dr115_ood": "DR 1.15 OOD",
}
CASE_NAMES = ("Nominal plant", "Sampled plant", "Low lateral grip", "High lateral grip")
CASE_COLORS = ("#64748b", "#0d8579", "#ba4a18", "#6f4c9b")


def configurations(selected):
    ranges = load_config(DR115)["domain_ranges"]
    ood_scale = load_config(REPORTS / "protocol.json")["ood_scale"]
    options = {
        "original": (BASE, load_config(BASE)["domain_ranges"]),
        "dr115": (DR115, ranges),
        "dr120": (DR120, load_config(DR120)["training_ranges"]),
        "teacher": (TEACHER, load_config(TEACHER)["domain_ranges"]),
        "dr115_ood": (
            REPORTS / "protocol.json",
            {name: [1 + ood_scale * (lo - 1), 1 + ood_scale * (hi - 1)] for name, (lo, hi) in ranges.items()},
        ),
    }
    return [(key, *options[key]) for key in dict.fromkeys(selected)]


def sampled_plants(configs, seed):
    nominal = make_domain_spec(load_config(BASE)["domain_ranges"])
    id_spec = make_domain_spec(load_config(DR115)["domain_ranges"], names=nominal.names)
    id_low, id_high = np.asarray(id_spec.low), np.asarray(id_spec.high)
    center = np.asarray(nominal.nominal_vector)
    rng = np.random.default_rng(seed)
    quantile = rng.random(nominal.size)
    friction = nominal.names.index("tire_p_dy1")
    vectors, labels = [center], ["nominal"]
    settings = []
    for key, source, ranges in configs:
        spec = make_domain_spec(ranges, names=nominal.names)
        low, high = np.asarray(spec.low), np.asarray(spec.high)
        sampled = low + quantile * (high - low)
        exterior = key == "dr115_ood"
        while exterior and np.all((sampled >= id_low) & (sampled <= id_high)):
            sampled = low + rng.random(len(low)) * (high - low)
        low_grip, high_grip = center.copy(), center.copy()
        low_grip[friction], high_grip[friction] = low[friction], high[friction]
        indices = [0, len(vectors), len(vectors) + 1, len(vectors) + 2]
        if exterior and any(np.all((vector >= id_low) & (vector <= id_high))
                            for vector in (sampled, low_grip, high_grip)):
            raise RuntimeError("Each OOD plant must be outside the current ID box")
        vectors.extend((sampled, low_grip, high_grip))
        labels.extend(f"{key}_{case}" for case in ("sample", "low_grip", "high_grip"))
        settings.append({
            "id": key,
            "label": LABELS[key],
            "source": str(source.relative_to(ROOT)),
            "source_sha256": sha(source),
            "sampling": "Uniform draw in the OOD shell" if exterior else "Uniform draw in the box",
            "video_cases": dict(zip(CASE_NAMES, indices)),
            "multipliers": ranges,
            "actual_bounds": {name: [float(lo), float(hi)] for name, lo, hi in zip(spec.names, low, high)},
        })
    return nominal, np.stack(vectors).astype(np.float32), labels, settings


def make_simulator(env, controller, count, *, record_substeps=False):
    worlds = env.batch_size
    x0 = jnp.zeros((worlds, 9), dtype=jnp.float32)
    x0 = x0.at[:, 0].set(env.track.xs[0])
    x0 = x0.at[:, 1].set(env.track.ys[0])
    x0 = x0.at[:, 4].set(env.track.yaws[0])
    initial = EnvState(
        x0, jnp.full(worlds, env.track.ss[0]), jnp.zeros(worlds, dtype=jnp.int32), jnp.zeros((worlds, 0))
    )
    zero = jnp.zeros(worlds, dtype=jnp.float32)

    @jax.jit
    def run(params, key):
        def act(carry, i):
            state, meters, alive, ey, worst, first_edge, first_invalid, controls = carry
            action, next_controls, forecast = controller.plan(state.x, controls, jax.random.fold_in(key, i))
            forecast = jnp.where(jnp.isfinite(forecast), forecast, state.x[None, :, :2])

            def advance(plant, _):
                previous, distance, moving, error, maximum, edge, invalid = plant
                result = env.step(previous, action, auto_reset=False, params=params)
                finite = jnp.isfinite(result.state.x).all(axis=-1) & jnp.isfinite(result.metrics["ey"])
                invalid = jnp.where(moving & ~finite, previous.step_count + 1, invalid)
                moving = moving & finite
                stepped = jax.tree.map(
                    lambda new, old: jnp.where(moving.reshape((worlds,) + (1,) * (new.ndim - 1)), new, old),
                    result.state,
                    previous,
                )
                length = env.track.length
                progress = jnp.mod(stepped.last_s - previous.last_s + length / 2, length) - length / 2
                error = jnp.where(moving, result.metrics["ey"], error)
                edge = jnp.where(moving & result.metrics["boundary"] & (edge == -1), stepped.step_count, edge)
                following = (
                    stepped, distance + progress, moving & ~result.done, error,
                    jnp.maximum(maximum, jnp.abs(error)), edge, invalid,
                )
                return following, stepped.x[..., jnp.array([0, 1, 4])] if record_substeps else None

            next_plant, substeps = jax.lax.scan(
                advance, (state, meters, alive, ey, worst, first_edge, first_invalid),
                None, length=controller.hold_steps,
            )
            after, distance, moving, error, maximum, edge, invalid = next_plant
            return (*next_plant, next_controls), (
                after.x, distance, moving, error, maximum, edge, invalid, forecast, substeps,
            )

        unset = jnp.full(worlds, -1, dtype=jnp.int32)
        carry = (initial, zero, jnp.ones(worlds, dtype=bool), zero, zero, unset, unset,
                 controller.initial_controls(worlds))
        return jax.lax.scan(act, carry, jnp.arange(count))[1]

    def simulate_batch(plants, seed):
        state, distance, alive, ey, worst, edge, invalid, plans, substeps = jax.device_get(
            run(plants, jax.random.PRNGKey(seed))
        )
        if not all(np.isfinite(value).all() for value in (state, distance, ey, worst, plans)):
            raise RuntimeError("Non-finite recorded simulation data")
        traces = {
            "state": np.concatenate((np.asarray(x0)[None], state), axis=0),
            "distance": np.concatenate((np.zeros((1, worlds)), distance), axis=0),
            "alive": np.concatenate((np.ones((1, worlds), dtype=bool), alive), axis=0),
            "offset": np.concatenate((np.zeros((1, worlds)), ey), axis=0),
            "max_offset": worst[-1],
            "first_edge_step": edge[-1],
            "first_invalid_step": invalid[-1],
            "forecast": np.swapaxes(plans, 1, 2),
        }
        if record_substeps:
            traces["substep_pose"] = substeps.reshape(-1, worlds, 3)
        return traces

    return simulate_batch


def simulate(env, controller, plants, count, seed):
    return make_simulator(env, controller, count)(plants, seed)


def record_case(i, parameters, labels, spec, traces, step_time, length):
    stopped = np.flatnonzero(~traces["alive"][:, i])
    end = int(stopped[0]) if len(stopped) else len(traces["state"]) - 1
    state = traces["state"][:end + 1, i]
    edge = int(traces["first_edge_step"][i])
    invalid = int(traces["first_invalid_step"][i]) if "first_invalid_step" in traces else -1
    return {
        "id": labels[i],
        "parameters": {name: float(x) for name, x in zip(spec.names, parameters[i])},
        "distance_m": float(traces["distance"][end, i]),
        "laps": float(traces["distance"][end, i] / length),
        "mean_speed_mps": float(np.mean(state[1:, 3])),
        "max_abs_offset_m": float(traces["max_offset"][i]),
        "max_abs_sideslip_deg": float(np.max(np.abs(np.rad2deg(state[:, 6])))),
        "first_edge_s": edge * step_time if edge >= 0 else None,
        "first_invalid_s": invalid * step_time if invalid >= 0 else None,
        "terminated": bool(len(stopped) and invalid < 0),
    }


def vehicle_outline(vehicle):
    length, width = vehicle["length"], vehicle["width"]
    return np.array([
        [length / 2, 0], [length / 4, width / 2], [-length / 2, width / 2],
        [-length / 2, -width / 2], [length / 4, -width / 2],
    ])


def render_video(path, setting, map_name, track, circle, traces, cases, seconds_per_frame, speed, vehicle,
                 *, nominal_parameters=None):
    from PIL import Image, ImageDraw, ImageFont

    size = (1280, 900)
    canvas = Image.new("RGB", size, "#eff3f7")
    static = ImageDraw.Draw(canvas)
    sans = "DejaVuSans.ttf"
    bold = "DejaVuSans-Bold.ttf"
    big, title, body, small = [ImageFont.truetype(font, sz) for font, sz in
                               ((bold, 33), (bold, 23), (sans, 19), (sans, 15))]
    muted, ink, forecast_color = "#536577", "#152b3c", "#326bc6"
    static.text((27, 18), f"{map_name}   /   {setting['label']}", fill=ink, font=big)
    low, high = setting["multipliers"]["m"]
    low_tire, high_tire = setting["multipliers"]["tire_p_dy1"]
    static.text(
        (28, 62), f"Chassis and actuator {low:.4f}–{high:.4f}×   |   Tires {low_tire:.4f}–{high_tire:.4f}×",
        fill=muted, font=body,
    )
    static.text((1254, 63), f"Target {speed:.2f} m/s", fill=ink, font=body, anchor="ra")
    static.text((28, 869), "Solid trail  /  simulated plant", fill=muted, font=small)
    static.text((290, 869), "Blue dots  /  MPPI nominal prediction", fill=forecast_color, font=small)
    static.text((1254, 869), "Lane-edge check uses the vehicle center", fill=muted, font=small, anchor="ra")

    centerline = np.column_stack((track.closed_xs, track.closed_ys))
    tangent = np.asarray(track.yaws)
    normals = np.column_stack((-np.sin(tangent), np.cos(tangent)))
    offsets = normals * (0.5 * np.asarray(track.widths))[:, None]
    bounds = [np.column_stack((track.xs, track.ys)) + sign * offsets for sign in (-1, 1)]
    outside, inside = bounds if circle.direction == 1 else bounds[::-1]
    pixels_per_meter = 141.0 / (circle.radius + circle.half_width)
    scaling = np.array([pixels_per_meter, -pixels_per_meter])
    physical_center = np.asarray(circle.center)

    def pixels(origin, xy):
        coords = (np.asarray(xy) - physical_center) * scaling + origin
        return [tuple(pair) for pair in coords]

    if nominal_parameters is None:
        nominal_parameters = cases[0]["parameters"]
    tiles = []
    for tile, ((label, index), color) in enumerate(zip(setting["video_cases"].items(), CASE_COLORS)):
        row, column = divmod(tile, 2)
        left, top = 24 + 622 * column, 98 + 382 * row
        origin = np.array([left + 157, top + 207])
        static.rounded_rectangle((left, top, left + 608, top + 367), radius=14, fill="white", outline="#d6e0e9")
        static.text((left + 16, top + 12), label, fill=ink, font=title)
        ratio = cases[index]["parameters"]["tire_p_dy1"] / nominal_parameters["tire_p_dy1"]
        static.text((left + 592, top + 16), f"Lateral grip {ratio:.4f}×", fill=color, font=small, anchor="ra")
        static.polygon(pixels(origin, outside), fill="#e1e9ef", outline="#778b9b", width=2)
        static.polygon(pixels(origin, inside), fill="#f9fbfc", outline="#778b9b", width=2)
        reference = pixels(origin, centerline)
        for start in range(0, len(reference) - 1, 4):
            static.line(reference[start:start + 3], fill="#a2afba", width=1)
        static.text((left + 340, top + 67), "Speed and lateral response", fill=muted, font=small)
        tiles.append((index, color, origin, left, top, pixels(origin, traces["state"][:, index, :2])))

    fps = 1 / seconds_per_frame
    frames = len(traces["state"])
    vehicle_xy = vehicle_outline(vehicle)
    pending = path.with_name(path.stem + ".pending.mp4")
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.8g}", "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-threads", "3", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(pending),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for i in range(frames):
                frame = canvas.copy()
                pen = ImageDraw.Draw(frame)
                pen.text((1254, 21), f"{i * seconds_per_frame:05.2f} s", fill=ink, font=title, anchor="ra")
                for index, color, origin, left, top, trail in tiles:
                    x = traces["state"][i, index]
                    active = traces["alive"][i, index]
                    if i:
                        pen.line(trail[:i + 1], fill=color, width=2)
                    if i < len(traces["forecast"]) and active:
                        for px, py in pixels(origin, traces["forecast"][i, index, ::2]):
                            pen.ellipse((px - 2, py - 2, px + 2, py + 2), fill=forecast_color)
                    sine, cosine = math.sin(x[4]), math.cos(x[4])
                    rotated = vehicle_xy @ np.array([[cosine, sine], [-sine, cosine]]) + x[:2]
                    pen.polygon(pixels(origin, rotated), fill=color if active else "#b72f42", outline="white")
                    values = (
                        ("Speed", f"{x[3]:.2f} m/s"),
                        ("Centerline offset", f"{traces['offset'][i, index] * 100:+.1f} cm"),
                        ("Body sideslip", f"{math.degrees(x[6]):+.1f}°"),
                        ("Progress", f"{traces['distance'][i, index] / track.length:.2f} laps"),
                    )
                    for line, (name, value) in enumerate(values):
                        ypos = top + 108 + 46 * line
                        pen.text((left + 340, ypos), name, fill=muted, font=small)
                        pen.text((left + 592, ypos - 1), value, fill=ink, font=body, anchor="ra")
                    now = i * seconds_per_frame
                    first_edge = cases[index]["first_edge_s"]
                    body_edge = cases[index].get("first_body_edge_s")
                    invalid = cases[index].get("first_invalid_s")
                    crossed = first_edge is not None and first_edge <= now
                    body_crossed = body_edge is not None and body_edge <= now
                    if invalid is not None and invalid <= now:
                        status = "Simulation became non-finite"
                    elif not active:
                        status = "Terminal center crossing"
                    elif crossed:
                        status = f"Center crossed at {first_edge:.2f} s"
                    elif body_crossed:
                        status = f"Body crossed at {body_edge:.2f} s"
                    else:
                        status = "Center inside lane"
                    failure_visible = crossed or body_crossed or not active
                    pen.text((left + 340, top + 313), status, fill="#b72f42" if failure_visible else color, font=body)
                encoder.stdin.write(frame.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"Failed to encode {path.name}")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--map", default="CircleDrift")
    parser.add_argument("--sets", nargs="+", choices=LABELS, default=list(LABELS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-speed", type=float, default=2.4)
    parser.add_argument("--duration", type=float, default=13.2)
    parser.add_argument("--samples", type=int, default=129)
    parser.add_argument("--horizon", type=int, default=18)
    parser.add_argument("--hold-steps", type=int, default=4)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if not args.no_video and not shutil.which("ffmpeg"):
        parser.error("ffmpeg is required to render MP4")
    recipe = load_config(BASE)["environment"]
    dt = recipe["timestep"]
    if args.hold_steps <= 0 or not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration and hold steps must be positive")
    frame_dt = dt * args.hold_steps
    count = round(args.duration / frame_dt)
    if count < 1:
        parser.error("duration must include at least one control interval")
    track_path = resolve_track_path(args.map)
    track = JaxTrack.from_centerline(track_path)
    circle = Circle.from_track(track)
    spec, values, labels, settings = sampled_plants(configurations(args.sets), args.seed)
    env = JaxRaceEnv(
        track, params=spec.nominal_params, batch_size=len(values), timestep=dt,
        max_episode_steps=count * args.hold_steps + 1, sensor_noise_enabled=False, steering_delay_steps=0,
        termination_boundary_margin_ratio=recipe["termination_boundary_margin_ratio"],
    )
    controller = CircleMPPI(circle, spec.nominal_params, dt, args.hold_steps, target_speed=args.target_speed,
                            horizon=args.horizon, samples=args.samples)
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"Simulating {len(values)} plants on {track_path.stem} with {jax.default_backend()}", flush=True)
    traces = simulate(env, controller, params_from_vector(spec, values), count, args.seed)
    np.savez_compressed(args.output / "trajectories.npz", **traces, physical_parameters=values)
    cases = [record_case(i, values, labels, spec, traces, dt, track.length) for i in range(len(values))]
    result = {
        "map": {"path": str(track_path), "sha256": sha(track_path), "radius_m": circle.radius,
                "lane_width_m": 2 * circle.half_width, "length_m": track.length},
        "seed": args.seed, "device": str(jax.devices()[0]), "physics_step_s": dt,
        "control_step_s": frame_dt, "simulated_duration_s": count * frame_dt,
        "terminal_margin_ratio": env.termination_boundary_margin_ratio,
        "planner": {"parameters": "f1tenth_std nominal", "target_speed_mps": args.target_speed,
                    "horizon": args.horizon, "samples": args.samples, "temperature": controller.temperature,
                    "noise_std_normalized": np.asarray(controller.noise_scale).tolist()},
        "settings": settings, "plants": cases,
    }
    atomic(args.output / "summary.json", result)
    for case in cases:
        print(f"{case['id']:23s} {case['laps']:.2f} laps  {case['max_abs_offset_m'] * 100:5.1f} cm max  "
              f"edge={case['first_edge_s']}  terminal={case['terminated']}", flush=True)
    if not args.no_video:
        vehicle = load_params("f1tenth_std")
        for setting in settings:
            path = args.output / f"{setting['id']}.mp4"
            render_video(path, setting, track_path.stem, track, circle, traces, cases,
                         frame_dt, args.target_speed, vehicle)
            print(path, flush=True)


if __name__ == "__main__":
    main()
