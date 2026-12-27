"""Verify external frozen sources and experiment settings without loading checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path


def verify(manifest, runs):
    snapshot = json.loads(manifest.read_text())
    root = runs / snapshot["run"]
    expected = dict(snapshot["frozen_sources"])
    expected.update({p: row["sha256"] for p, row in snapshot["config_snapshots"].items()})
    if not snapshot["config_snapshots"] or not snapshot["frozen_sources"]:
        raise ValueError(f"Empty source or config snapshot in {manifest}")
    for name, digest in expected.items():
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Snapshot mismatch at {path}")
    return len(expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("manifest", type=Path, nargs="+")
    args = parser.parse_args()
    for manifest in args.manifest:
        print(manifest, verify(manifest, args.runs), "files verified")
