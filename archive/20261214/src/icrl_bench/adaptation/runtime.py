"""Explicit native simulation and device checks for adaptation jobs."""

import jax

from icrl_bench.pipelines.f1tenth_config import trainer_config
from icrl_bench.env.factory import make_env


def require_device(cpu=False):
    if cpu and any(d.platform != "cpu" for d in jax.devices()):
        raise RuntimeError("Set JAX_PLATFORMS=cpu for a CPU fixture")


def create_env(store, worlds):
    recipe = store.recipe()
    config = trainer_config(recipe)
    if recipe["environment"].get("sensor_noise_enabled") or recipe["environment"].get(
        "obs_delay_max_steps", 0
    ):
        raise ValueError("The current adaptation protocol requires clean observable history")
    env = make_env(
        recipe,
        config,
        num_envs=worlds,
        seed=recipe.get("seed", 0),
        auto_reset=False,
        mode="student",
        cross_probability=0.0,
    ).base
    if store.manifest().get("track") != env.track_source:
        raise ValueError("Track CSV differs from the frozen adaptation inputs")
    return env
