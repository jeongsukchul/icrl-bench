"""Compare a small, deterministic DarkPoint FM rollout across two source trees."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def collect(source, target):
    import json

    import jax
    import jax.numpy as jnp
    import run_crax_fm_policy as fm

    from icrl_bench.artifacts import restored

    fm.configure_paper_model()
    settings = fm.teacher.TaskSettings(**json.loads((source / "teacher/fit.json").read_text())["settings"])
    reference = restored(source / "teacher/policy.msgpack")
    model = restored(source / "models/fm/model.msgpack")
    params = {k: reference[k] for k in ("actor", "reward_value", "cost_value")}
    protocol = fm.posterior.Protocol("darkpoint", 2, 9)
    design, key = fm.study.common_design(protocol, "ID", 2, 2026121001)
    collector = fm.make_collector(
        protocol, settings, reference, particles=16, nfe=16, hold=8, temperature=0.40530285239219666
    )
    result = collector(model, params, *design, key, jnp.int32(2 * protocol.T))
    arrays = [np.asarray(x) for x in jax.tree.leaves(result)]
    if not all(np.isfinite(x).all() for x in arrays):
        raise ValueError("Non-finite rollout")
    np.savez(target, *arrays)


def compare(before, source):
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for root in (before.resolve(), Path(__file__).resolve().parents[1]):
            path = Path(tmp) / f"{len(paths)}.npz"
            paths.append(path)
            # Isolate module globals and avoid executing the other tree's tools.
            env = dict(os.environ, JAX_PLATFORMS="cpu")
            env["PYTHONPATH"] = os.pathsep.join(
                [
                    str(root / "src"),
                    str(root / "tools"),
                    str(Path(__file__).resolve().parent),
                    env.get("PYTHONPATH", ""),
                ]
            )
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from check_darkpoint_rollout import collect; from pathlib import Path; "
                    "import sys; collect(Path(sys.argv[1]),sys.argv[2])",
                    source.resolve(),
                    path,
                ],
                cwd=tmp,
                env=env,
                check=True,
            )
        with np.load(paths[0]) as old, np.load(paths[1]) as new:
            if old.files != new.files:
                raise ValueError("Rollout leaf count changed")
            for name in old.files:
                np.testing.assert_array_equal(old[name], new[name], strict=True, err_msg=name)
            print(len(old.files), "identical rollout arrays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument(
        "--source", type=Path, required=True, help="Shared Teacher and FM preparation directory"
    )
    args = parser.parse_args()
    compare(args.before, args.source)
