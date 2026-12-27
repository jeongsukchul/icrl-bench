"""Run the seed-independent exact, prior, donor and privileged controls once per split."""

import argparse
import json
from pathlib import Path

from icrl_bench.artifacts import restored, sha
from icrl_bench.context.native_latent_teacher import TaskSettings
from icrl_bench.pipelines.controlled import rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--split", choices=("ID", "OOD"), required=True)
    parser.add_argument("--study", type=Path, default=Path("runs/experiment_c"))
    args = parser.parse_args()
    recipe = json.loads((args.study / "config.json").read_text())
    teacher = args.source / "teacher"
    settings = json.loads((teacher / "fit.json").read_text())["settings"]
    path = teacher / "policy.msgpack"
    if sha(path) != recipe["teacher_sha256"]:
        raise ValueError("Teacher does not match Experiment C")
    out = args.study / "controls"
    out.mkdir(exist_ok=True)
    rollout(
        dict(recipe["cfg"], controls=True), restored(path), TaskSettings(**settings), None, out, (args.split,)
    )


if __name__ == "__main__":
    main()
