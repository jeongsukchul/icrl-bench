"""Explicit YAML recipes and a small set of human-facing rollout names."""

import json
from copy import deepcopy
from dataclasses import fields
from pathlib import Path

import yaml

from icrl_bench.rl.ppo import SamplerPPOConfig


def merge(base, override):
    out = deepcopy(base)
    for key, value in override.items():
        out[key] = (
            merge(out[key], value)
            if isinstance(value, dict) and isinstance(out.get(key), dict)
            else deepcopy(value)
        )
    return out


def load_config(path, parents=()):
    path = Path(path).resolve()
    if path in parents:
        raise ValueError("Recursive recipe inheritance")
    contents = path.read_text()
    data = json.loads(contents) if path.suffix.lower() == ".json" else yaml.safe_load(contents)
    if not isinstance(data, dict):
        raise ValueError("A recipe must be a YAML or JSON mapping")
    parent = data.pop("extends", None)
    if parent:
        data = merge(load_config(path.parent / parent, parents + (path,)), data)
    return data


def trainer_config(recipe):
    values = dict(recipe.get("ppo", {}))
    for public, internal in [
        ("rollout_length", "unroll_length"),
        ("minibatch_size", "batch_size"),
        ("ppo_epochs", "num_epochs"),
    ]:
        if public in values:
            if internal in values:
                raise ValueError("Use one name for " + public)
            values[internal] = values.pop(public)
    allowed = {f.name for f in fields(SamplerPPOConfig)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError("Unknown PPO settings: " + ", ".join(sorted(unknown)))
    for key in ["policy_hidden_layer_sizes", "value_hidden_layer_sizes", "cost_value_hidden_layer_sizes"]:
        if key in values:
            values[key] = tuple(values[key])
    return SamplerPPOConfig(**values)
