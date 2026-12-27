"""Screen joint DR configurations with the existing CircleDrift MPPI and render failures."""

import argparse
import csv
import itertools
import json
import subprocess
import tempfile
import time
from pathlib import Path

import jax
import numpy as np
from run_mppi_circle import (
    BASE,
    DR115,
    ROOT,
    Circle,
    CircleMPPI,
    JaxRaceEnv,
    JaxTrack,
    make_simulator,
    record_case,
    render_video,
    vehicle_outline,
)

from icrl_bench.artifacts import atomic, sha
from icrl_bench.pipelines.f1tenth_config import load_config
from icrl_bench.env.domain import make_domain_spec, params_from_vector
from icrl_bench.env.parameters import load_params

REFERENCE = ROOT / "runs/MPPI_CircleDrift_20261126/summary.json"
DRAW_SEED = 20261126
GROUPS = ("uniform", "low_grip_corner")
VIDEO_TRACES = ("state", "offset", "alive", "distance", "forecast")


def inside_box(values, spec):
    return np.all((values >= np.asarray(spec.low)) & (values <= np.asarray(spec.high)), axis=-1)


def domain_samples(settings, draws, stress, seed):
    names = tuple(load_config(BASE)["domain_ranges"])
    lateral = names.index("tire_p_dy1")
    id_spec = make_domain_spec(load_config(DR115)["domain_ranges"], names=names)
    rng = np.random.default_rng(seed)
    quantiles = rng.random((draws, len(names)))
    vertices = np.array(list(itertools.product((0.0, 1.0), repeat=len(names))))
    low_grip = vertices[vertices[:, lateral] == 0.0]
    corners = low_grip[rng.choice(len(low_grip), size=stress, replace=False)]
    for setting in settings:
        spec = make_domain_spec(setting["multipliers"], names=names)
        low, high = np.asarray(spec.low), np.asarray(spec.high)
        uniform = (low + quantiles * (high - low)).astype(np.float32)
        stress_values = np.where(corners == 0.0, low, high)
        if setting["id"] == "dr115_ood":
            rejected = inside_box(uniform, id_spec)
            while rejected.any():
                uniform[rejected] = rng.uniform(low, high, (rejected.sum(), len(names)))
                rejected = inside_box(uniform, id_spec)
            if inside_box(stress_values, id_spec).any():
                raise ValueError("Each OOD corner must lie outside the ID box")
        values = np.concatenate((uniform, stress_values))
        if not inside_box(values, spec).all() or len(np.unique(values, axis=0)) != len(values):
            raise ValueError(f"Invalid or repeated samples in {setting['id']}")
        yield setting, spec, values


def footprint_overhang(poses, circle, outline):
    """Signed worst overlap of the rendered body with either circular lane edge."""
    heading = poses[..., 2]
    cos, sin = np.cos(heading), np.sin(heading)
    rotation = np.stack((np.stack((cos, sin), -1), np.stack((-sin, cos), -1)), -2)
    vertices = outline @ rotation + (poses[..., :2] - np.asarray(circle.center))[..., None, :]
    outer_radius = np.linalg.norm(vertices, axis=-1).max(axis=-1)
    edges = np.roll(vertices, -1, axis=-2) - vertices
    along = np.clip(-(vertices * edges).sum(axis=-1) / (edges**2).sum(axis=-1), 0, 1)
    inner_radius = np.linalg.norm(vertices + along[..., None] * edges, axis=-1).min(axis=-1)
    return np.maximum(outer_radius - circle.radius, circle.radius - inner_radius) - circle.half_width


def classify_cases(setting, spec, values, traces, draws, circle, track, step_time):
    names = [f"{setting['id']}-U{i + 1:03}" if i < draws
             else f"{setting['id']}-C{i - draws + 1:03}" for i in range(len(values))]
    overhang = footprint_overhang(traces["substep_pose"], circle, vehicle_outline(load_params()))
    cases = []
    for i, name in enumerate(names):
        case = record_case(i, values, names, spec, traces, step_time, track.length)
        body_steps = np.flatnonzero(overhang[:, i] > 0)
        failure = next((reason for bad, reason in (
            (case["first_invalid_s"] is not None, "nonfinite"),
            (case["terminated"], "terminal"),
            (case["first_edge_s"] is not None, "center_exit"),
            (case["laps"] < 1, "incomplete_lap"),
            (len(body_steps) > 0, "body_only"),
        ) if bad), None)
        cases.append(dict(
            case, setting=setting["id"], sampling=GROUPS[0] if i < draws else GROUPS[1], failure=failure,
            first_body_edge_s=(int(body_steps[0]) + 1) * step_time if len(body_steps) else None,
            max_body_overhang_m=float(max(overhang[:, i].max(), 0.0)),
            multipliers={k: float(v / n) for k, v, n in zip(spec.names, values[i], spec.nominal_vector.tolist())},
        ))
    return cases


def scan(folder, draws, stress):
    reference = load_config(REFERENCE)
    track_path = Path(reference["map"]["path"])
    if sha(track_path) != reference["map"]["sha256"]:
        raise RuntimeError("CircleDrift differs from the previous MPPI experiment")
    track = JaxTrack.from_centerline(track_path)
    circle = Circle.from_track(track)
    step_time, frame_time = reference["physics_step_s"], reference["control_step_s"]
    hold_steps = round(frame_time / step_time)
    steps = round(reference["simulated_duration_s"] / frame_time)
    planner = reference["planner"]
    spec = make_domain_spec(load_config(BASE)["domain_ranges"])
    shape = draws + stress
    env = JaxRaceEnv(
        track, params=spec.nominal_params, batch_size=shape, timestep=step_time,
        max_episode_steps=steps * hold_steps + 1, sensor_noise_enabled=False, steering_delay_steps=0,
        termination_boundary_margin_ratio=reference["terminal_margin_ratio"],
    )
    controller = CircleMPPI(
        circle, spec.nominal_params, step_time, hold_steps, target_speed=planner["target_speed_mps"],
        horizon=planner["horizon"], samples=planner["samples"], temperature=planner["temperature"],
    )
    np.testing.assert_array_equal(controller.noise_scale, planner["noise_std_normalized"])
    simulate = make_simulator(env, controller, steps, record_substeps=True)
    folder.mkdir(parents=True, exist_ok=False)
    atomic(folder / "protocol.json", {
        "reference": str(REFERENCE.relative_to(ROOT)), "reference_sha256": sha(REFERENCE),
        "draw_seed": DRAW_SEED, "planner_seed": reference["seed"], "uniform_per_setting": draws,
        "low_grip_corners_per_setting": stress, "physics_step_s": step_time, "frame_step_s": frame_time,
        "geometry": "Rendered body outline against fitted circular lane edges at every physics step",
        "device": jax.devices()[0].device_kind,
    })
    for setting, domain, values in domain_samples(reference["settings"], draws, stress, DRAW_SEED):
        started = time.monotonic()
        print(f"Testing {setting['id']} with {shape} plants", flush=True)
        traces = simulate(params_from_vector(domain, values), reference["seed"])
        cases = classify_cases(setting, domain, values, traces, draws, circle, track, step_time)
        indices = [i for i, case in enumerate(cases) if case["failure"]]
        key = setting["id"]
        if indices:
            np.savez_compressed(folder / f"{key}_failures.npz", **{k: traces[k][:, indices] for k in VIDEO_TRACES})
        atomic(folder / f"{key}.json", {"tested": len(values), "failures": [cases[i] for i in indices]})
        counts = {g: sum(cases[i]["sampling"] == g for i in indices) for g in GROUPS}
        driving = sum(cases[i]["failure"] != "body_only" for i in indices)
        print(f"{key} results {counts}, driving {driving}, seconds {time.monotonic() - started:.1f}", flush=True)


def severity(case):
    order = {"nonfinite": 4, "terminal": 3, "center_exit": 2, "incomplete_lap": 1, "body_only": 0}
    depth = case["max_body_overhang_m"] if case["failure"] == "body_only" else case["max_abs_offset_m"]
    return order[case["failure"]], depth


def render(folder):
    reference = load_config(REFERENCE)
    protocol = load_config(folder / "protocol.json")
    if sha(REFERENCE) != protocol["reference_sha256"]:
        raise RuntimeError("The previous MPPI results changed after the sweep")
    track = JaxTrack.from_centerline(reference["map"]["path"])
    circle = Circle.from_track(track)
    settings = reference["settings"]
    results = {s["id"]: load_config(folder / f"{s['id']}.json") for s in settings}
    frame_dt = protocol["frame_step_s"]
    clip_seconds = reference["simulated_duration_s"] + frame_dt
    nominal = reference["plants"][0]["parameters"]
    cols = ("id", "setting", "sampling", "failure", "laps", "mean_speed_mps", "max_abs_offset_m",
            "first_edge_s", "first_body_edge_s", "max_body_overhang_m", "first_invalid_s", "terminated")
    failures = [c for s in settings for c in results[s["id"]]["failures"]]
    with (folder / "failures.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*cols, *nominal, *(f"{name}_multiplier" for name in nominal)])
        for row in sorted(failures, key=severity, reverse=True):
            writer.writerow([*(row[k] for k in cols), *(row["parameters"][k] for k in nominal),
                             *(row["multipliers"][k] for k in nominal)])

    groups = {}
    for s in settings:
        key = s["id"]
        rows = results[key]["failures"]
        groups[key] = {}
        for kind, n in zip(GROUPS, (protocol["uniform_per_setting"], protocol["low_grip_corners_per_setting"])):
            part = [r for r in rows if r["sampling"] == kind]
            groups[key][kind] = {"tested": n, **{reason: sum(r["failure"] == reason for r in part) for reason in
                                                ("nonfinite", "terminal", "center_exit", "incomplete_lap", "body_only")}}
        if sum(part["tested"] for part in groups[key].values()) != results[key]["tested"]:
            raise RuntimeError(f"Incorrect sweep count for {key}")

    videos = {}
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        for kind in ("center_or_completion", "body_only"):
            clips = []
            for setting in settings:
                key = setting["id"]
                rows = results[key]["failures"]
                eligible = sorted(
                    (i for i, r in enumerate(rows) if (r["failure"] == "body_only") == (kind == "body_only")),
                    key=lambda i: severity(rows[i]), reverse=True,
                )
                if not eligible:
                    continue
                selected = eligible
                if kind == "body_only":
                    selected = []
                    for group in GROUPS:
                        from_group = [i for i in eligible if rows[i]["sampling"] == group]
                        selected.extend(from_group[:2])
                    selected.extend([i for i in eligible if i not in selected][:4 - len(selected)])
                with np.load(folder / f"{key}_failures.npz", allow_pickle=False) as saved:
                    traces = {k: saved[k][:, selected] for k in VIDEO_TRACES}
                for start in range(0, len(selected), 4):
                    chosen = [rows[i] for i in selected[start:start + 4]]
                    video_cases = {f"{r['id'].rsplit('-', 1)[-1]}  {r['failure'].replace('_', ' ')}": i
                                   for i, r in enumerate(chosen)}
                    panel = stage / f"{kind}_{len(clips):02}.mp4"
                    render_video(
                        panel, dict(setting, video_cases=video_cases), Path(reference["map"]["path"]).stem,
                        track, circle, {k: v[:, start:start + 4] for k, v in traces.items()}, chosen,
                        frame_dt, reference["planner"]["target_speed_mps"], load_params(), nominal_parameters=nominal,
                    )
                    clips.append({"file": panel.name, "start_s": clip_seconds * len(clips), "setting": key,
                                  "ids": [r["id"] for r in chosen]})
            if clips:
                listing = stage / "concat.txt"
                listing.write_text("".join(f"file {c['file']}\n" for c in clips))
                combined = stage / f"{kind}.mp4"
                subprocess.run(["ffmpeg", "-v", "error", "-f", "concat", "-safe", "1", "-i", str(listing),
                                "-c", "copy", "-movflags", "+faststart", str(combined)], check=True)
                combined.replace(folder / combined.name)
                videos[combined.name] = [{k: v for k, v in c.items() if k != "file"} for c in clips]

    atomic(folder / "summary.json", dict(protocol, counts=groups, tested=sum(v["tested"] for v in results.values()),
                                         failures=len(failures), videos=videos))
    print(f"Failure results written to {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scan", "render"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--draws", type=int, default=128)
    parser.add_argument("--corners", type=int, default=32)
    args = parser.parse_args()
    if args.stage == "scan":
        if args.draws < 1 or not 0 <= args.corners <= 128:
            parser.error("Use at least one uniform draw and between zero and 128 corners")
        scan(args.output, args.draws, args.corners)
    else:
        render(args.output)


if __name__ == "__main__":
    main()
