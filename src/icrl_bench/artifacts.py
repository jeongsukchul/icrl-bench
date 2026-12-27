"""Small, explicit run directories and atomic, versioned local artifacts."""

import hashlib
import json
import os
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def durable_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending." + str(os.getpid()))
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic(path, value):
    durable_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def log(folder, row):
    folder = Path(folder)
    atomic(folder / "status.json", row)
    with (folder / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps(row, allow_nan=False), flush=True)


def restored(path):
    import jax
    import jax.numpy as jnp
    from flax.serialization import msgpack_restore

    return jax.tree_util.tree_map(jnp.asarray, msgpack_restore(Path(path).read_bytes()))


def result(folder, **values):
    import importlib.metadata
    import time

    import jax

    versions = {
        name: importlib.metadata.version(name) for name in ["jax", "jaxlib", "flax", "optax", "numpy", "chex"]
    }
    source = Path(__file__).resolve().parent
    sources = {
        str(p.relative_to(source)): sha(p)
        for p in source.rglob("*")
        if p.is_file() and p.suffix in {".py", ".yaml", ".yml"}
    }
    atomic(
        Path(folder) / "result.json",
        dict(
            completed=True,
            recorded_unix=time.time(),
            device=jax.devices()[0].device_kind,
            matmul_precision=str(jax.config.jax_default_matmul_precision),
            software_versions=versions,
            source_sha256=sources,
            **values,
        ),
    )


class Artifacts:
    """No default study path, hidden experiment imports, or implicit checkpoints."""

    def __init__(self, root, *, fixture=False):
        self.fixture = bool(fixture)
        root = Path(root).expanduser().resolve()
        self.root = root / "discarded/cpu" if fixture else root

    def frozen(self):
        path = self.root / "data/frozen_params.msgpack"
        receipt = self.manifest()
        if sha(path) != receipt["frozen_policy_sha256"]:
            raise RuntimeError("Frozen Student parameters changed")
        return restored(path)

    def manifest(self):
        return json.loads((self.root / "manifest.json").read_text())

    def recipe(self):
        return json.loads((self.root / "recipe.json").read_text())

    def output(self, name, group="runs", *, cpu=False):
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("A run name must be one path component")
        if cpu and not self.fixture:
            return self.root / "discarded" / group / name
        return self.root / group / name

    def checked_model(self, name):
        folder = self.output(name)
        receipt = json.loads((folder / "result.json").read_text())
        path = folder / "best.msgpack"
        if (
            not receipt.get("completed")
            or sha(path) != receipt["checkpoint_sha256"]
            or receipt.get("discarded_CPU_fixture", False)
            and not self.fixture
        ):
            raise RuntimeError("Incomplete or changed model: " + name)
        return restored(path), receipt

    def verify_dataset(self, receipt):
        manifest = json.loads((self.root / "reports/observed_dataset.json").read_text())["files"]
        for name, digest in receipt["dataset_sha256"].items():
            if manifest.get(name) != digest or sha(self.root / "data" / name) != digest:
                raise RuntimeError("Frozen dataset changed: " + name)

    def dataset(self):
        manifest = json.loads((self.root / "reports/observed_dataset.json").read_text())
        self.verify_dataset({"dataset_sha256": manifest["files"]})
        return manifest
