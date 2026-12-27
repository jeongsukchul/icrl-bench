"""Retain the source package's notices in every exported code bundle."""

import shutil
from pathlib import Path


def copy_licenses(destination):
    source = Path(__file__).resolve().parents[1] / "assets/licenses"
    target = Path(destination) / "licenses"
    target.mkdir()
    for path in source.glob("*.txt"):
        shutil.copyfile(path, target / path.name)
