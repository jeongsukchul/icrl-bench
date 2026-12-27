"""Bounded local c8/c16 -> z8 comparison with frozen code and per-stage resume.

Setup under JAX_PLATFORMS=cpu. The monitor uses only explicitly named, idle
V100s; it never signals another process or schedules remote hosts.
"""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + f".pending.{os.getpid()}")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def setup(project, root):
    root.mkdir(parents=True, exist_ok=False)
    for name in ["code", "configs", "reports", "logs", "runs", "inputs"]:
        (root / name).mkdir()
    shutil.copytree(project / "src", root / "source/src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(project / "data/tracks", root / "source/data/tracks")
    shutil.copy2(__file__, root / "code/run_context_comparison.py")
    jobs, inputs = [], {}
    for family in [1, 2, 3]:
        teacher = project / f"runs/RMA_DR12_20261119/cost20/runs/teacher_cost20_seed{family}"
        student = project / f"runs/RMA_FM_selection_20261121/learning/runs/student_cost20_seed{family}"
        initial = root / f"inputs/teacher_seed{family}"
        initial.mkdir()
        for name in ["recipe.json", "latest.msgpack", "policy.msgpack", "inputs.json"]:
            os.link(teacher / name, initial / name)
            inputs[str(initial / name)] = digest(initial / name)
        adapter = root / f"inputs/student_seed{family}.msgpack"
        os.link(student / "policy.msgpack", adapter)
        inputs[str(initial / "latest.msgpack")] = digest(initial / "latest.msgpack")
        inputs[str(adapter)] = digest(adapter)
        for cdim in [16, 8]:
            name = f"c{cdim}_seed{family}"
            recipe = json.loads((teacher / "recipe.json").read_text())
            recipe.update(
                seed=family,
                updates=48,
                evaluate_every=0,
                checkpoint_every=8,
                frozen_sampler_from=str(initial),
                wandb={"enabled": False},
            )
            recipe["environment"]["map"] = str(root / "source/data/tracks/Silverstone.csv")
            recipe["rma"] = dict(physical_context=cdim == 16, cross_probability=0.0)
            student_recipe = dict(
                ppo=dict(rollout_length=1024, minibatch_size=4096),
                student=dict(
                    chunks=102,
                    learning_rate=5e-4,
                    critic_target="nstep",
                    n_steps=1024,
                    domain_refresh_chunks=2,
                    cross_probability=0.0,
                    checkpoint_every=16,
                ),
            )
            atomic(root / f"configs/{name}.json", dict(teacher=recipe, student=student_recipe))
            jobs.append(dict(name=name, family=family, context_dimension=cdim, status="pending", attempts=0))
    files = {
        str(p.relative_to(root)): digest(p)
        for folder in ["source", "code", "configs"]
        for p in (root / folder).rglob("*")
        if p.is_file()
    }
    atomic(root / "reports/manifest.json", dict(files=files, inputs=inputs))
    atomic(
        root / "reports/protocol.json",
        dict(
            raw_context_dimensions=[8, 16],
            latent_dimension=8,
            physical_DR_dimension=8,
            families=[1, 2, 3],
            vehicle_context_fields=[
                "actual_steering",
                "body_vx",
                "body_vy",
                "yaw_rate",
                "front_wheel_speed",
                "rear_wheel_speed",
                "front_slip_ratio",
                "rear_slip_ratio",
            ],
            encoder="One MLP c->256ELU->128ELU->z8,tanh; actor/Q unchanged",
            initialization="Same trained Cost20 Teacher/Student per family; only c16 encoder adds zero input rows",
            physical_sampler="Same frozen final Cost20 proposal for both arms of each family",
            PPO="PPO-Lag, collision budget0; existing DR box and noise/delay unchanged",
            teacher_updates=48,
            teacher_actions=48 * 256 * 2048,
            student_chunks=102,
            student_actions=102 * 256 * 1024,
            cross_context_exploration=0.0,
            cross_context_reason="Matched arms; avoid supplying a Student true hidden state for DR cross proposals",
            FM_target="Stored z8=E_frozen(c_current); FM predicts z directly, never encodes generated z again",
            FM_condition="history50x18,current98,nominal_z8; no true c",
            FM_updates=32768,
            FM_collection="2x256 uniform-ID worlds,6144 actions,stride32; whole-world validation",
            evaluation="ID and OOD shell1.4 separately;128 worlds/family,6144 actions; same reset/physics/noise seeds",
            methods=["nominal", "uniform", "hardmin5", "hardmin20"],
            action_candidates=20,
            world_hypotheses=20,
            critic="Reused single reward Q and single cost Q; no new ensemble",
            wallclock_includes_compilation=True,
            scope_note="Both arms use direct-z FM; previous theta-space FM is a separate historical algorithm",
            support_note="Training targets lie in frozen E(c) image; coordinate box projection alone does not guarantee image membership",
        ),
    )
    atomic(root / "reports/queue.json", dict(created=time.time(), jobs=jobs))


def verify(root):
    manifest = json.loads((root / "reports/manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if digest(root / name) != expected:
            raise RuntimeError("Frozen source/config changed: " + name)
    for name, expected in manifest["inputs"].items():
        if digest(name) != expected:
            raise RuntimeError("Initialization changed: " + name)


def worker(root, name):
    verify(root)
    sys.path.insert(0, str(root / "source/src"))
    import jax

    from icrl_bench.adaptation import latent_flow
    from icrl_bench.artifacts import atomic as save
    from icrl_bench.rma.student import run as train_student
    from icrl_bench.pipelines.f1tenth import run as train_teacher

    if (
        len(jax.devices()) != 1
        or jax.devices()[0].platform != "gpu"
        or "V100" not in jax.devices()[0].device_kind
    ):
        raise RuntimeError("This comparison requires one explicitly allocated V100")
    jax.config.update("jax_default_matmul_precision", "highest")
    config = json.loads((root / f"configs/{name}.json").read_text())
    family = int(config["teacher"]["seed"])
    job = root / "runs" / name
    job.mkdir(exist_ok=True)

    def completed(stage):
        path = job / stage
        if (path / "result.json").exists():
            return True
        if path.exists() and not (path / "latest.msgpack").exists():
            # Preserve interrupted partial artifacts rather than overwriting them.
            path.rename(path.with_name(stage + f"_interrupted_{time.time_ns()}"))
        return False

    def stage(label):
        save(
            job / "stage.json",
            dict(stage=label, timestamp=time.time(), gpu=os.environ.get("CUDA_VISIBLE_DEVICES")),
        )
        print(f"STAGE {name}: {label}", flush=True)

    if not completed("teacher"):
        stage("teacher")
        path = job / "teacher"
        checkpoint = path / "latest.msgpack"
        train_teacher(
            config["teacher"],
            path,
            updates=config["teacher"]["updates"],
            resume=checkpoint if checkpoint.exists() else None,
            initialize=None if checkpoint.exists() else root / f"inputs/teacher_seed{family}/latest.msgpack",
        )
    from icrl_bench.artifacts import restored

    trained = restored(job / "teacher/policy.msgpack")["params"]
    encoder = trained["policy"]["params"]["encoder"]
    cdim = 16 if config["teacher"]["rma"]["physical_context"] else 8
    assert encoder["Dense_0"]["kernel"].shape == (cdim, 256)
    assert encoder["Dense_2"]["bias"].shape == (8,)
    assert trained["policy"]["params"]["motor"]["Dense_0"]["kernel"].shape[0] == 106
    assert all(trained[k]["params"]["Dense_0"]["kernel"].shape[0] == 1008 for k in ["value", "cost_value"])
    if cdim == 16:
        assert bool((encoder["Dense_0"]["kernel"][8:] != 0).any()), "New physical inputs did not learn"
    save(job / "dimension_check.json", dict(c=cdim, z=8, motor_input=106, Q_input=1008))
    jax.clear_caches()
    if not completed("student"):
        stage("student")
        path = job / "student"
        checkpoint = path / "latest.msgpack"
        train_student(
            job / "teacher",
            config["student"],
            path,
            resume=checkpoint if checkpoint.exists() else None,
            adapter_init=root / f"inputs/student_seed{family}.msgpack",
        )
    jax.clear_caches()
    if not completed("data"):
        stage("data")
        latent_flow.collect(job / "student", job / "data", 2026112200 + 10 * family)
    jax.clear_caches()
    if not completed("fm"):
        stage("fm")
        latent_flow.fit(job / "data", job / "fm", 2026112300 + family)
    jax.clear_caches()
    for cohort in ["ID", "OOD"]:
        for method in ["nominal", "uniform", "hardmin5", "hardmin20"]:
            label = cohort + "_" + method
            if not completed(label):
                stage(label)
                latent_flow.evaluate(
                    job / "student",
                    job / "data",
                    job / "fm",
                    job / label,
                    2026112400 + family,
                    cohort,
                    method,
                )
                jax.clear_caches()
    stage("complete")
    atomic(job / "complete.json", dict(completed=True, recorded=time.time()))


def idle_gpus(allowed):
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True
    )
    busy = {r.split(",")[0].strip() for r in processes.splitlines()}
    return [
        uuid
        for row in rows.splitlines()
        for uuid, name, memory, util in [[s.strip() for s in row.split(",")]]
        if uuid in allowed and uuid not in busy and "V100" in name and int(memory) <= 100 and int(util) < 15
    ]


def report(root, queue):
    lines = ["Physical context c8/c16 -> latent z8; direct-z FM", time.strftime("%Y-%m-%d %H:%M:%S %Z")]
    for job in queue["jobs"]:
        path = root / "runs" / job["name"]
        stage = (
            json.loads((path / "stage.json").read_text())["stage"]
            if (path / "stage.json").exists()
            else "pending"
        )
        status = None
        for label in [stage, "teacher" if stage == "teacher" else "student" if stage == "student" else ""]:
            if label and (path / label / "status.json").exists():
                status = json.loads((path / label / "status.json").read_text())
                break
        progress = ""
        if status:
            progress = " " + str({k: status[k] for k in ["update", "chunk", "seconds"] if k in status})
        lines.append(f"{job['name']}: {job['status']}, stage={stage}{progress}")
    results = []
    for path in (root / "runs").glob("c*_seed*/[IO][DO]*_*/result.json"):
        r = json.loads(path.read_text())
        r["family"] = int(path.parents[1].name.rsplit("seed", 1)[1])
        results.append(r)
    for cohort in ["ID", "OOD"]:
        lines.append(cohort + " ONLY")
        for cdim in [8, 16]:
            for method in ["nominal", "uniform", "hardmin5", "hardmin20"]:
                matched = [
                    r
                    for r in results
                    if r["cohort"] == cohort
                    and r["physical_context_dimension"] == cdim
                    and r["method"] == method
                ]
                if matched:
                    events, worlds = (
                        sum(r["collision_events"] for r in matched),
                        sum(r["worlds"] for r in matched),
                    )
                    avg = sum(r["mean_Return"] * r["worlds"] for r in matched) / worlds
                    lines.append(
                        f" c{cdim} {method}: {events}/{worlds} collisions ({100 * events / worlds:.2f}%), Return={avg:.2f}, families={[r['family'] for r in matched]}"
                    )
    atomic(root / "reports/evaluation_results.json", results)
    text = "\n".join(lines) + "\n"
    (root / "reports/progress.txt").write_text(text)
    return text


def monitor(root, python, allowed):
    verify(root)
    lock = (root / "reports/monitor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    queue = json.loads((root / "reports/queue.json").read_text())
    processes = {}
    last_report = ""
    while True:
        for name, (process, stream) in list(processes.items()):
            code = process.poll()
            if code is None:
                continue
            stream.close()
            job = next(j for j in queue["jobs"] if j["name"] == name)
            job.update(
                status="complete" if code == 0 else "pending" if job["attempts"] < 2 else "failed",
                exit_code=code,
            )
            del processes[name]
        # A restarted monitor also follows its existing detached workers.
        for job in queue["jobs"]:
            if job["status"] == "running" and job["name"] not in processes:
                try:
                    os.kill(job["pid"], 0)
                except ProcessLookupError:
                    job["status"] = (
                        "complete"
                        if (root / "runs" / job["name"] / "complete.json").exists()
                        else "pending"
                        if job["attempts"] < 2
                        else "failed"
                    )
        busy = {j.get("gpu") for j in queue["jobs"] if j["status"] == "running"}
        for gpu in idle_gpus(allowed):
            if gpu in busy:
                continue
            pending = next((j for j in queue["jobs"] if j["status"] == "pending"), None)
            if pending is None:
                break
            pending["attempts"] += 1
            stream = (root / "logs" / (pending["name"] + f"_attempt{pending['attempts']}.log")).open("a")
            cores = "16-19" if allowed.index(gpu) % 2 == 0 else "24-27"
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=gpu,
                JAX_PLATFORMS="cuda",
                JAX_DEFAULT_MATMUL_PRECISION="highest",
                XLA_PYTHON_CLIENT_PREALLOCATE="false",
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                PYTHONDONTWRITEBYTECODE="1",
                PYTHONPATH=str(root / "source/src"),
                SAFE_RACING_TRACKS=str(root / "source/data/tracks"),
            )
            process = subprocess.Popen(
                [
                    "taskset",
                    "-c",
                    cores,
                    python,
                    str(root / "code/run_context_comparison.py"),
                    "--study",
                    str(root),
                    "--worker",
                    pending["name"],
                ],
                cwd=root,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            pending.update(status="running", gpu=gpu, pid=process.pid, started=time.time())
            processes[pending["name"]] = process, stream
            busy.add(gpu)
        atomic(root / "reports/queue.json", queue)
        current = report(root, queue)
        # Print only changed progress; never send external messages or W&B reports.
        if current.splitlines()[2:] != last_report.splitlines()[2:]:
            print(current, flush=True)
            last_report = current
        if all(j["status"] in {"complete", "failed"} for j in queue["jobs"]):
            return
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--worker")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--gpus", nargs="+")
    args = parser.parse_args()
    root = Path(args.study).resolve()
    if args.setup:
        setup(Path(__file__).resolve().parents[1], root)
    elif args.worker:
        worker(root, args.worker)
    elif args.gpus:
        monitor(root, args.python, args.gpus)
    else:
        parser.error("Choose --setup, --worker or monitor --gpus")


if __name__ == "__main__":
    main()
