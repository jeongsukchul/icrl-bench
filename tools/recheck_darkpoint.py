"""Replay all frozen estimators and controls in one compiled computation."""
import json
import sys
from pathlib import Path

import numpy as np
from report_darkpoint_decision import report

from icrl_bench.artifacts import restored, sha
from icrl_bench.context.native_latent_teacher import TaskSettings
from icrl_bench.pipelines.controlled import rollout


def extract(path, target, ids):
    dest = target/path.name
    target.mkdir(parents=True, exist_ok=True)
    result = {}
    with np.load(path) as data:
        for name, a in data.items():
            if name in ("prior_count", "posterior_count", "valid", "hit"):
                a = a.reshape(len(a), 10, -1)[:, ids].reshape(len(a), -1)
            elif name not in ("xy", "order", "budget", "seeds"):
                a = a[ids]
            result[name] = a
    if dest.exists():
        with np.load(dest) as data:
            for name, a in result.items():
                np.testing.assert_array_equal(data[name], a)
    else:
        np.savez_compressed(dest, **result)


def main():
    teacher = Path(sys.argv[1])/"teacher"
    base = Path("runs/darkpoint_decision")
    root = base/"matched"
    root.mkdir(exist_ok=True)
    recipe = json.loads((base/"config.json").read_text())
    cfg = recipe["cfg"]
    cfg["unified"] = True
    (root/"config.json").write_text(json.dumps(recipe, indent=2))
    assert sha(teacher/"policy.msgpack") == recipe["teacher_sha256"]
    settings = TaskSettings(**json.loads((teacher/"fit.json").read_text())["settings"])
    ref = restored(teacher/"policy.msgpack")
    for seed in cfg["seeds"]:
        src = base/str(seed)
        checkpoint = src/"heads.msgpack"
        assert sha(checkpoint) == json.loads((src/"fit.json").read_text())["sha256"]
        dest = root/"joint"/str(seed)
        dest.mkdir(parents=True, exist_ok=True)
        rollout(cfg, ref, settings, restored(checkpoint), dest)
        for split in ("ID", "OOD"):
            path = dest/f"drive_{split}.npz"
            extract(path, root/str(seed), [0,1,2,3,4])
            extract(path, root/"controls", [6,7,8,9])
            extract(path, root/"held"/"controls", [5,7,8,9])
        print(seed, "matched", flush=True)
    report(root)


if __name__ == "__main__":
    main()
