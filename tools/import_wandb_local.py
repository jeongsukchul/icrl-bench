#!/usr/bin/python3
"""Import indexed offline streams into the user's local W&B server, preserving run IDs."""

import argparse
import base64
import fcntl
import getpass
import json
import os
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

BASE = Path.home() / ".local/share/icrl-wandb-server"
SOURCE = Path("~/sukchul/icrl-bench/outputs/offline")
URL = "http://127.0.0.1:8080"
PROJECT = "icrl-bench"
CLI = Path.home() / "miniconda3/envs/f1/bin/wandb"
KEY = Path.home() / ".config/icrl-bench/local-wandb.key"


class LocalOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise SystemExit("Unexpected redirect from the local W&B service")


def local_api(key):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalOnly())
    auth = base64.b64encode(("api:" + key).encode()).decode()

    def execute(query, **variables):
        payload = json.dumps({"query": query, "variables": variables}).encode()
        req = urllib.request.Request(
            URL + "/graphql",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": "Basic " + auth},
        )
        try:
            with opener.open(req, timeout=20) as response:
                result = json.load(response)
        except (urllib.error.URLError, ValueError):
            raise SystemExit("Check the local W&B service and local API key.") from None
        if result.get("errors"):
            raise SystemExit(result["errors"][0]["message"][:250])
        return result["data"]

    return execute


def local_login(*, replace=False, interactive=True):
    """Use the live tracker's private, loopback-only credential. No cloud fallback."""
    try:
        info = KEY.lstat()
    except FileNotFoundError:
        info = None
    if info and (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise SystemExit("Expected a private key file owned by the current user.")
    prompt = replace or info is None
    if prompt:
        if not interactive or not sys.stdin.isatty():
            raise SystemExit("Sign in once in an interactive terminal with import-runs --login.")
        key = getpass.getpass(f"{URL}/authorize  local API key (hidden): ").strip()
    else:
        key = KEY.read_text().strip()
    if not key:
        raise SystemExit("No local key. Run import-runs --login.")
    api = local_api(key)
    viewer = api("query { viewer { entity } }")["viewer"]
    if not viewer or not viewer.get("entity"):
        raise SystemExit("Local W&B login failed. Run import-runs --login.")
    if prompt:
        KEY.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=KEY.parent, delete=False) as file:
            try:
                file.write(key + "\n")
                file.flush()
                os.replace(file.name, KEY)
            finally:
                Path(file.name).unlink(missing_ok=True)
    return key, viewer["entity"]


def indexed_runs(root):
    result = {}
    previous = {}
    for run in json.loads((root / "index.json").read_text()):
        if not run.get("wandb"):
            continue
        path = (root / run["wandb"]).resolve(strict=True)
        if (
            path.parent.parent != (root / "wandb").resolve()
            or path.suffix != ".wandb"
            or not path.stat().st_size
        ):
            raise ValueError("Invalid offline path")
        uid = path.stem[4:]
        if not path.stem.startswith("run-") or not uid or uid in result:
            raise ValueError("Invalid or duplicate W&B ID")
        result[uid] = (path, run["labels"])
        for old in run.get("previous_ids", []):
            if len(old) != 20 or any(c not in "0123456789abcdef" for c in old) or old in previous:
                raise ValueError("Invalid or ambiguous previous snapshot")
            previous[old] = uid
    if not result:
        raise ValueError("No indexed offline runs")
    if previous.keys() & result.keys():
        raise ValueError("Cannot supersede a current run")
    return result, previous


def existing_runs(api, entity):
    query = """
    query Listed($entity:String!, $name:String!, $cursor:String) {
      project(entityName:$entity, name:$name) {
        runs(first:100, after:$cursor) {
          edges { node { id name group displayName tags jobType } }
          pageInfo { endCursor hasNextPage }
        }
      }
    }"""
    found = {}
    cursor = None
    while True:
        project = api(query, entity=entity, name=PROJECT, cursor=cursor)["project"]
        if not project:
            return found
        page = project["runs"]
        for item in page["edges"]:
            node = item["node"]
            found[node["name"]] = node
        if not page["pageInfo"]["hasNextPage"]:
            return found
        cursor = page["pageInfo"]["endCursor"]


def update_existing(api, node, labels):
    # Only metadata is sent. Never rewrite metrics, config, notes or the user's other tags.
    tags = set(node.get("tags") or [])
    if any(tag.startswith("suite=") for tag in labels["tags"]):
        # Replace labels generated by the older exporter. Preserve hand-written tags.
        tags -= {
            "task=DarkPoint",
            "task=DarkPoint-Multimodal",
            "suite=standard",
            "suite=multimodal",
            "snapshot=current",
            "snapshot=previous",
        }
    tags = sorted(tags | set(labels["tags"]))
    if (
        node["displayName"] == labels["name"]
        and node["group"] == labels["group"]
        and node.get("jobType") == labels["job_type"]
        and tags == sorted(node.get("tags") or [])
    ):
        return False
    result = api(
        """
        mutation Labels($id:String!, $display:String!, $group:String!, $tags:[String!], $job:String!) {
          upsertBucket(input:{id:$id,displayName:$display,groupName:$group,tags:$tags,jobType:$job}) {
            bucket { id displayName group tags }
          }
        }""",
        id=node["id"],
        display=labels["name"],
        group=labels["group"],
        tags=tags,
        job=labels["job_type"],
    )
    saved = result["upsertBucket"]["bucket"]
    if (saved["id"], saved["displayName"], saved["group"], sorted(saved["tags"])) != (
        node["id"],
        labels["name"],
        labels["group"],
        tags,
    ):
        raise RuntimeError("Could not confirm W&B metadata update")
    return True


def mark_previous(api, node, labels):
    # Keep all logged data. Remove the older copy from the active seed group.
    return update_existing(
        api,
        node,
        {
            "group": "Previous · " + labels["group"],
            "name": node["displayName"],
            "job_type": node.get("jobType") or labels["job_type"],
            "tags": ["snapshot=previous" if t == "snapshot=current" else t for t in labels["tags"]],
        },
    )


def refresh():
    repo = SOURCE.parents[1]
    env = os.environ.copy()
    env.update(PYTHONPATH=str(repo / "src"), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    subprocess.run(
        [CLI.with_name("python"), "-m", "icrl_bench.tracking.offline"], cwd=repo, env=env, check=True
    )


def live_match(labels, live_tags):
    """A live worker already handles this study, learner and seed."""
    if labels["task"] != "DarkPoint":
        return False
    identity = {
        t.partition(" · fit")[0] if t.startswith("study=") else t
        for t in labels["tags"]
        if t.startswith(("study=", "method=", "seed="))
    }
    return len(identity) == 3 and any(identity <= tags for tags in live_tags)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check", action="store_true", help="Inspect local files without sending data")
    options.add_argument("--refresh", action="store_true", help="Export new local records before importing")
    options.add_argument("--login", action="store_true", help="Verify and replace the stored local API key")
    options.add_argument("--check-login", action="store_true", help="Verify login without importing")
    options.add_argument(
        "--auto", action="store_true", help="Sync offline results missing from live tracking"
    )
    args = parser.parse_args()
    if args.login or args.check_login:
        _, entity = local_login(replace=args.login, interactive=args.login)
        print(f"Authenticated to {URL}/{entity}/{PROJECT}")
        return
    if args.check:
        return sync(args)
    with (BASE / "import.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sync(args)


def sync(args):
    if args.auto or args.refresh:
        refresh()
    runs, previous = indexed_runs(SOURCE)
    groups = {labels["group"] for _, labels in runs.values()}
    print(f"{len(runs)} runs / {len(groups)} groups -> {URL} / {PROJECT}")
    print(dict(Counter(labels["task"] for _, labels in runs.values())))
    if args.check:
        return
    subprocess.run([BASE / "server", "status"], check=True)
    key, entity = local_login(interactive=not args.auto)
    api = local_api(key)
    current = existing_runs(api, entity)
    if args.auto:
        live_tags = [set(n["tags"]) for n in current.values() if "source=live" in (n["tags"] or [])]
        # Avoid repeated uploads of intermediate XLand snapshots. The live monitor
        # owns active DarkPoint jobs. Controlled studies publish their curves separately.
        runs = {
            uid: item
            for uid, item in runs.items()
            if item[1]["task"] in ("DarkPoint", "DarkPoint-Multimodal") and not live_match(item[1], live_tags)
        }
        previous = {old: uid for old, uid in previous.items() if uid in runs}
    already_present = set(current)
    paths = [str(path) for uid, (path, _) in runs.items() if uid not in current]
    env = {k: v for k, v in os.environ.items() if not k.startswith("WANDB_")}
    env.update(
        WANDB_BASE_URL=URL,
        WANDB_API_KEY=key,
        WANDB_ERROR_REPORTING="false",
        TMPDIR=str(BASE / "tmp"),
        NO_PROXY="localhost,127.0.0.1",
        no_proxy="localhost,127.0.0.1",
    )
    for offset in range(0, len(paths), 16):
        subprocess.run(
            [
                CLI,
                "sync",
                "--no-mark-synced",
                "--entity",
                entity,
                "--project",
                PROJECT,
                *paths[offset : offset + 16],
            ],
            cwd=BASE,
            env=env,
            check=True,
        )
    if paths:
        current = existing_runs(api, entity)
    changed = sum(
        update_existing(api, current[uid], labels)
        for uid, (_, labels) in runs.items()
        if uid in current and (not args.auto or uid not in already_present)
    )
    print(f"New uploads: {len(paths)}. Metadata updated: {changed}.")
    if runs.keys() - current.keys():
        raise SystemExit("Some runs are not visible yet. Run again to check the missing IDs.")
    archived = sum(
        mark_previous(api, current[old], runs[uid][1])
        for old, uid in previous.items()
        if old in current and "snapshot=previous" not in (current[old]["tags"] or [])
    )
    print(f"Earlier snapshots moved out of current groups: {archived}")
    print(f"{URL}/{entity}/{PROJECT}")


if __name__ == "__main__":
    main()
