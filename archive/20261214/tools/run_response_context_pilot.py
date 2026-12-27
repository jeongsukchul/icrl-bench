"""Run a matched c16/z8 pilot with dynamics-supervised Teacher and steering FM."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARENT_NAME = "RMA_c16_z8_FM_20261122"
TEACHER_UPDATES = 24
STUDENT_CHUNKS = 32
DATA_SEED = 2026112701
FM_SEED = 2026112801
EVAL_SEED = 2026113001
FM_UPDATES = 32768


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def setup(project, study):
    import yaml

    parent = project / "runs" / PARENT_NAME / "cost20"
    study.mkdir(parents=True, exist_ok=False)
    for folder in ("logs", "reports", "code", "inputs", "runs"):
        (study / folder).mkdir()
    shutil.copytree(project / "src", study / "source/src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(project / "data/tracks", study / "source/data/tracks")
    shutil.copy2(__file__, study / "code/pilot.py")
    shutil.copy2(parent / "diagnostics/c_vs_z/probe.py", study / "code/replay_helpers.py")
    source = parent / "runs/c16_seed1"
    source_recipe = read(source / "teacher/recipe.json")
    shutil.copy2(source / "teacher/latest.msgpack", study / "inputs/teacher.msgpack")
    shutil.copy2(source / "student/policy.msgpack", study / "inputs/student.msgpack")
    sampler = Path(source_recipe["frozen_sampler_from"])
    shutil.copytree(sampler, study / "inputs/sampler")
    assert source_recipe["ppo"]["safety_bound"] == 0.0
    source_recipe.update(
        seed=30101,
        updates=TEACHER_UPDATES,
        checkpoint_every=8,
        evaluate_every=0,
        frozen_sampler_from=str(study / "inputs/sampler"),
        wandb={"enabled": False},
    )
    source_recipe["environment"]["map"] = str(study / "source/data/tracks/Silverstone.csv")
    response = yaml.safe_load((project / "configs/context16_response.yaml").read_text())["teacher"]
    for name in ("control", "response"):
        recipe = json.loads(json.dumps(source_recipe))
        if name == "response":
            recipe["teacher"].update(response)
        write(study / "inputs" / f"{name}.json", recipe)
    write(
        study / "reports/protocol.json",
        dict(
            physical_context_dimension=16,
            latent_dimension=8,
            pretrained_family=1,
            primary="response_Teacher_and_steering_FM_vs_matched_control",
            teacher_updates=TEACHER_UPDATES,
            student_chunks=STUDENT_CHUNKS,
            teacher_response=response,
            FM_seed=FM_SEED,
            FM_updates=FM_UPDATES,
            FM_steering_coefficient=0.02,
            FM_steering_scale=0.05,
            FM_checkpoint_selection="Minimum same held-out velocity MSE",
            collection=dict(seed=DATA_SEED, worlds=128, horizon=6144, stride=32, repeats=2, cohort="ID"),
            evaluation=dict(seed=EVAL_SEED, worlds=128, horizon=6144, cohorts=["ID", "OOD"]),
            FM_rollouts="One uniform flow draw per step. No critic selection.",
        ),
    )


def require_v100():
    import jax

    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu" or "V100" not in devices[0].device_kind:
        raise RuntimeError("Allocate one idle V100 per pilot worker")
    jax.config.update("jax_default_matmul_precision", "highest")
    return devices[0].device_kind


def complete(folder):
    if (folder / "result.json").exists():
        return True
    if folder.exists() and not (folder / "latest.msgpack").exists():
        raise RuntimeError(f"Partial artifact without restart checkpoint: {folder}")
    return False


def prepare(study, arm):
    import jax
    import numpy as np

    from icrl_bench.adaptation import latent_flow
    from icrl_bench.rma.student import run as train_student
    from icrl_bench.pipelines.f1tenth import run as train_teacher

    root = study / "runs" / arm
    recipe = read(study / "inputs" / f"{arm}.json")
    teacher = root / "teacher"
    if not complete(teacher):
        print(f"STAGE {arm} teacher", flush=True)
        resume = teacher / "latest.msgpack"
        train_teacher(
            recipe,
            teacher,
            updates=TEACHER_UPDATES,
            resume=resume if resume.exists() else None,
            initialize=None if resume.exists() else study / "inputs/teacher.msgpack",
        )
    jax.clear_caches()

    student = root / "student"
    if not complete(student):
        print(f"STAGE {arm} student", flush=True)
        resume = student / "latest.msgpack"
        train_student(
            teacher,
            {
                "ppo": {"rollout_length": 1024, "minibatch_size": 4096},
                "student": {
                    "learning_rate": 5e-4,
                    "cross_probability": 0.0,
                    "n_steps": 1024,
                    "checkpoint_every": 8,
                },
            },
            student,
            chunks=STUDENT_CHUNKS,
            resume=resume if resume.exists() else None,
            adapter_init=study / "inputs/student.msgpack",
        )
    jax.clear_caches()

    data = root / "data"
    if not complete(data):
        print(f"STAGE {arm} collect ID", flush=True)
        latent_flow.collect(student, data, DATA_SEED, worlds=128)
    with np.load(data / "pairs.npz") as archive:
        c, z, held = archive["c"], archive["target_z"], archive["validation"]
    # Same linear readout and whole-world split for both learned encoders.
    features = np.column_stack((z.astype(np.float64), np.ones(len(z))))
    hidden = np.column_stack((c[:, 8], c[:, 12] - c[:, 13])).astype(np.float64)
    regularizer = np.diag([1e-3] * 8 + [0.0])
    training = features[~held]
    readout = np.linalg.solve(training.T @ training + regularizer, training.T @ hidden[~held])
    error = features[held] @ readout - hidden[held]
    teacher_params, _ = latent_flow.load_student(student)
    input_kernel = np.asarray(teacher_params["policy"]["teacher"]["params"]["encoder"]["Dense_0"]["kernel"])
    write(
        root / "representation.json",
        dict(
            hidden_targets=["normalized_actual_steering", "normalized_front_minus_rear_wheel_speed"],
            validation_linear_readout_RMSE=np.sqrt(np.mean(error**2, axis=0)).tolist(),
            validation_label_std=hidden[held].std(0).tolist(),
            leading_two_variance_share=float(
                np.linalg.eigvalsh(np.cov(z[~held], rowvar=False))[-2:].sum()
                / np.var(z[~held], axis=0, ddof=1).sum()
            ),
            state_to_DR_input_weight_norm=float(
                np.linalg.norm(input_kernel[8:]) / np.linalg.norm(input_kernel[:8])
            ),
        ),
    )
    write(root / "ready.json", dict(ready=True, arm=arm))
    print(f"STAGE {arm} training data ready", flush=True)


def evaluate_fm(study, arm, objective, device):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from replay_helpers import held_out, read_inputs, replay

    from icrl_bench.adaptation import latent_flow
    from icrl_bench.artifacts import restored, sha
    from icrl_bench.flow.adjoint import VectorField

    root = study / "runs" / arm
    assert read(root / "ready.json")["ready"]
    data, student = root / "data", root / "student"
    fitted = root / f"fm_{objective}"
    print(f"STAGE {arm} {objective} FM", flush=True)
    if not complete(fitted):
        latent_flow.fit(
            data,
            fitted,
            FM_SEED,
            updates=FM_UPDATES,
            student=student,
            steering_coefficient=0.02 if objective == "steering" else 0.0,
        )
    ref = read(fitted / "result.json")
    assert ref["source_policy_sha256"] == sha(student / "policy.msgpack")
    weights = restored(fitted / "best.msgpack")
    params, recipe = latent_flow.load_student(student)
    field = VectorField(hidden=tuple(ref["hidden"]), dimension=8)
    inputs = read_inputs(root)
    offline = held_out(params, field, weights, None, inputs, 1)
    write(fitted / "held_out_actions.json", offline)
    mean, scale = inputs[-2:]
    del inputs
    jax.clear_caches()

    drive = replay(
        params,
        recipe,
        field,
        jnp.asarray(mean),
        jnp.asarray(scale),
        1,
        scenario_seed=EVAL_SEED,
    )
    for cohort in ("ID", "OOD"):
        uniform = fitted / f"{cohort}_uniform.json"
        if not uniform.exists():
            print(f"STAGE {arm} {objective} {cohort} FM drive", flush=True)
            result, collided, returns = drive(cohort, weights)
            np.savez_compressed(uniform.with_suffix(".npz"), collided=collided, returns=returns)
            write(uniform, dict(result, device=device, steering_coefficient=ref["steering_coefficient"]))
    if objective == "plain":
        jax.clear_caches()
        for cohort in ("ID", "OOD"):
            nominal = root / f"{cohort}_nominal"
            if not complete(nominal):
                print(f"STAGE {arm} {cohort} Nominal drive", flush=True)
                latent_flow.evaluate(student, data, fitted, nominal, EVAL_SEED, cohort, "nominal")
    write(fitted / "complete.json", dict(complete=True, arm=arm, objective=objective))
    print(f"STAGE {arm} {objective} complete", flush=True)


def report(study):
    rows, diagnostics = [], {}
    for cohort in ("ID", "OOD"):
        identity = set()
        for arm in ("control", "response"):
            root = study / "runs" / arm
            diagnostics[arm] = read(root / "representation.json")
            nominal = read(root / f"{cohort}_nominal/result.json")
            identity.add(nominal["physical_draws_identity"])
            rows.append(
                dict(
                    cohort=cohort,
                    teacher=arm,
                    method="nominal",
                    worlds=nominal["worlds"],
                    collisions=nominal["collision_events"],
                    return_mean=nominal["mean_Return"],
                )
            )
            for objective in ("plain", "steering"):
                folder = root / f"fm_{objective}"
                assert read(folder / "complete.json")["complete"]
                measured = read(folder / f"{cohort}_uniform.json")
                identity.add(measured["physics_identity"])
                rows.append(
                    dict(
                        cohort=cohort,
                        teacher=arm,
                        method=objective,
                        worlds=measured["worlds"],
                        collisions=measured["collisions"],
                        return_mean=measured["mean_return"],
                        held_out_steering_RMSE=read(folder / "held_out_actions.json")["direct_z"][
                            "action_sample_rmse_to_teacher"
                        ][0],
                    )
                )
        assert len(identity) == 1
    for row in rows:
        print(
            f"{row['cohort']} {row['teacher']:8} {row['method']:8}: "
            f"{row['collisions']:3}/{row['worlds']} collisions, Return={row['return_mean']:.2f}"
        )
    write(study / "reports/summary.json", dict(complete=True, rows=rows, representation=diagnostics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("setup")
    sub.add_parser("report")
    train = sub.add_parser("prepare")
    train.add_argument("arm", choices=("control", "response"))
    evaluate = sub.add_parser("fm")
    evaluate.add_argument("arm", choices=("control", "response"))
    evaluate.add_argument("objective", choices=("plain", "steering"))
    args = parser.parse_args()
    study = args.study.resolve()
    if args.stage == "setup":
        setup(ROOT, study)
    elif args.stage == "report":
        report(study)
    else:
        sys.path.insert(0, str(study / "source/src"))
        device = require_v100()
        if args.stage == "prepare":
            prepare(study, args.arm)
        else:
            evaluate_fm(study, args.arm, args.objective, device)


if __name__ == "__main__":
    main()
