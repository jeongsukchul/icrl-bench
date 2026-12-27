"""Snapshot closed research logs and artifacts into one private history directory.

The source workspace is read-only. Logs are compressed; large immutable
artifacts use hard links on the same filesystem. Original paths remain usable
by running experiments. The archive is deliberately outside the Git worktree.
"""

import argparse
import hashlib
import json
import os
import stat
import tarfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def open_files():
    found = set()
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            for fd in (process / "fd").iterdir():
                try:
                    found.add(os.path.realpath(fd))
                except OSError:
                    pass
        except (OSError, PermissionError):
            pass
    return found


def kind(path):
    if path.suffix.lower() in {".log", ".out", ".jsonl"} or path.name in {
        "result.json",
        "status.json",
        "completion.json",
        "report.json",
        "summary.json",
    }:
        return "log"
    if path.suffix.lower() in {
        ".pdf",
        ".ppt",
        ".pptx",
        ".msgpack",
        ".onnx",
        ".npz",
        ".npy",
        ".ckpt",
        ".pt",
        ".pth",
        ".zip",
    }:
        return "artifact"
    return None


class HashedReader:
    def __init__(self, stream):
        self.stream, self.digest = stream, hashlib.sha256()

    def read(self, size=-1):
        data = self.stream.read(size)
        self.digest.update(data)
        return data


def archive(source, destination, *, minimum_age_hours=48, apply=False):
    source, destination = source.resolve(), destination.resolve()
    if destination == source or source in destination.parents:
        raise ValueError("History must be outside the source workspace")
    destination.mkdir(parents=True, exist_ok=False, mode=0o700)
    busy, cutoff = open_files(), time.time() - minimum_age_hours * 3600
    selected = []
    skipped = Counter()
    for folder, dirs, names in os.walk(source, followlinks=False):
        rel = Path(folder).relative_to(source)
        dirs[:] = [
            d
            for d in dirs
            if d not in {".git", "__pycache__", ".venv", "venv", "node_modules", "maps"}
            and not (Path(folder) / d).is_symlink()
        ]
        if rel.parts[:2] == ("experiments", "active"):
            dirs[:] = []
            skipped["active_experiment_directories"] += 1
            continue
        for name in names:
            path = Path(folder) / name
            category = kind(path)
            if category is None or path.is_symlink():
                continue
            try:
                info = path.stat()
                if not stat.S_ISREG(info.st_mode):
                    continue
                if info.st_mtime > cutoff or str(path.resolve()) in busy:
                    skipped["recent_or_open_files"] += 1
                    continue
                selected.append((path, category, info))
            except OSError:
                skipped["unreadable"] += 1
    atomic = destination / "index.jsonl"
    counts = Counter()
    sizes = Counter()
    log_archive = tarfile.open(destination / "logs.tar.gz", "w:gz", compresslevel=3) if apply else None
    try:
        with atomic.open("x") as manifest:
            for index, (path, category, before) in enumerate(selected):
                relative = str(path.relative_to(source))
                record = dict(
                    original=relative,
                    category=category,
                    bytes=before.st_size,
                    mtime_ns=before.st_mtime_ns,
                    inode=before.st_ino,
                    device=before.st_dev,
                )
                if apply:
                    if category == "log":
                        with path.open("rb") as stream:
                            reader = HashedReader(stream)
                            info = log_archive.gettarinfo(path, arcname=relative)
                            log_archive.addfile(info, reader)
                            record.update(
                                storage="logs.tar.gz", member=relative, sha256=reader.digest.hexdigest()
                            )
                    else:
                        target = destination / "artifacts" / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.link(path, target)
                        # A hard link keeps identical immutable bytes without
                        # reading/copying terabytes or disrupting training I/O.
                        record.update(storage=str(target.relative_to(destination)), hardlink=True)
                    after = path.stat()
                    if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                        after.st_ino,
                        after.st_size,
                        after.st_mtime_ns,
                    ):
                        raise RuntimeError("Source changed during archive: " + relative)
                manifest.write(json.dumps(record) + "\n")
                counts[category] += 1
                sizes[category] += before.st_size
                if index % 1000 == 0:
                    manifest.flush()
                    print(
                        json.dumps(dict(processed=index, files=len(selected), counts=dict(counts))),
                        flush=True,
                    )
    finally:
        if log_archive is not None:
            log_archive.close()
    result = dict(
        completed=True,
        applied=apply,
        source=str(source),
        destination=str(destination),
        created_utc=datetime.now(timezone.utc).isoformat(),
        counts=dict(counts),
        bytes=dict(sizes),
        skipped=dict(skipped),
        minimum_age_hours=minimum_age_hours,
        original_files_preserved=True,
        active_experiments_excluded=True,
        artifact_integrity="Same inode/device/size/mtime retained by hard link; no expensive full checkpoint rehash",
        log_integrity="SHA256 in index.jsonl for every tar member",
    )
    (destination / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (destination / "README.md").write_text(
        "# Private research history\n\nClosed text logs are in `logs.tar.gz`; `index.jsonl` records original paths and hashes.\n"
        "Past documents, datasets and checkpoints are grouped by original path under `artifacts/` using hard links.\n"
        "Source files remain available to old experiments. Keep this directory outside Git.\n"
    )
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--minimum-age-hours", type=float, default=48)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    archive(args.source, args.destination, minimum_age_hours=args.minimum_age_hours, apply=args.apply)
