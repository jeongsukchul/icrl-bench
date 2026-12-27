"""Small YAML vehicle presets, with explicit one-level inheritance."""

import copy
from importlib.resources import files

import yaml


def load_params(name="f1tenth_std"):
    if "/" in name or "\\" in name or name.startswith("."):
        raise ValueError("Use a vehicle preset name")
    path = files("icrl_bench.assets").joinpath("vehicles", name + ".yaml")
    data = yaml.safe_load(path.read_text())
    if "_base" in data:
        base = load_params(data["_base"])
        base.update(data.get("_overrides", {}))
        return base
    return copy.deepcopy(data)
