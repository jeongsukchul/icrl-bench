"""Tests for swapping only a posterior or its readout within the same learner."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from icrl_bench.inference.readout import read_candidates
from icrl_bench.inference.spec import LatentSpec
from icrl_bench.pipelines.darkpoint_study import validate

CONFIG = Path(__file__).resolve().parents[1] / "configs/studies/darkpoint"


def test_darkpoint_design():
    for name in ("mixture", "paired", "strict", "matched"):
        cfg = yaml.safe_load((CONFIG / f"{name}.yaml").read_text())
        validate(cfg)
    cells = {(a["estimator"], a["readout"]) for a in cfg["arms"].values()}
    assert cells == {(m, r) for m in ("fm", "gaussian", "gmm") for r in ("mean", "sample")}
    for change in (
        dict(explicit=False),
        dict(readout="set"),
        dict(full_budget=True),
        dict(readout="typo"),
        dict(estimator="none", readout="zero", explicit=False),
    ):
        with pytest.raises(ValueError):
            validate(dict(cfg, arms={"bad": dict(cfg["arms"]["fm_sample"], **change)}))


@pytest.mark.parametrize("estimator", ["gaussian", "gmm", "fm"])
def test_common_readout(estimator):
    key = jax.random.PRNGKey(17)
    candidates = jnp.arange(24, dtype=float).reshape(3, 4, 2)
    mean, ess = read_candidates(candidates, LatentSpec(estimator, "mean", 4), key)
    np.testing.assert_array_equal(mean, candidates.mean(1))
    np.testing.assert_array_equal(ess, jnp.full(3, 4))
    sample, _ = read_candidates(candidates, LatentSpec(estimator, "sample", 4), key)
    flat, _ = read_candidates(
        candidates, LatentSpec(estimator, "tilt", 4, 0.4), key, teacher_cost=jnp.zeros((3, 4))
    )
    np.testing.assert_array_equal(sample, flat)
    with pytest.raises(ValueError):
        read_candidates(candidates, LatentSpec(estimator, "sample", 2), key)


def test_darkpoint_rejects_different_adapter_and_budget():
    from icrl_bench.pipelines.darkpoint_study import matched_signature

    cfg = yaml.safe_load((CONFIG / "matched.yaml").read_text())
    manifest = dict(study=cfg, teacher="teacher", archive="teacher_data")

    def run(arm):
        return dict(
            **cfg,
            task="darkpoint",
            seed=42,
            latent_input=arm,
            treatment=cfg["arms"][arm],
            teacher_sha256="teacher",
            archive_sha256="teacher_data",
            batch=cfg["batch_size"],
            total_transitions=cfg["total_steps"],
            adapter_sha256="same",
            frozen_estimator=True,
            history_retained=True,
            standardized=True,
        )

    adapters = {}
    a = matched_signature(manifest, run("gaussian_sample"), "gaussian_sample", 42, adapters)
    b = matched_signature(manifest, run("gaussian_mean"), "gaussian_mean", 42, adapters)
    assert a == b
    for change in (dict(adapter_sha256="other"), dict(utd=1), dict(batch=256)):
        with pytest.raises(ValueError):
            matched_signature(manifest, dict(run("gaussian_mean"), **change), "gaussian_mean", 42, adapters)
