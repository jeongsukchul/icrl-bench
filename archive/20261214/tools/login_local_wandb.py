"""Store a verified API key exclusively for the loopback W&B tracker."""

import getpass
import os
import sys
import tempfile
from pathlib import Path

from import_wandb_local import URL, local_api


def main():
    if not sys.stdin.isatty():
        raise SystemExit("Use an interactive terminal.")
    key = getpass.getpass(f"{URL}/authorize  local API key (hidden): ").strip()
    if not key:
        raise SystemExit("No API key supplied.")
    viewer = local_api(key)("{viewer {entity}}")["viewer"]
    if not viewer or not viewer.get("entity"):
        raise SystemExit("Local W&B login failed.")
    folder = Path.home() / ".config/icrl-bench"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as file:
        file.write(key + "\n")
    os.replace(file.name, folder / "local-wandb.key")
    print(f"Authenticated to {URL}/{viewer['entity']}/icrl-bench")


if __name__ == "__main__":
    main()
