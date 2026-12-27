"""Tests for swapping only a posterior or its readout within the same learner."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from icrl_bench.inference.readout import read_candidates
from icrl_bench.inference.spec import XLAND_MATCHED, LatentSpec
from icrl_bench.learners.ppo import xland_joint as joint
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


@pytest.mark.parametrize("estimator", ["fm", "gaussian"])
def test_xland_replay_and_axis(estimator):
    keys = jax.random.split(jax.random.PRNGKey(321), 3)
    h = jax.random.normal(keys[0], (3, 64))
    head = joint.init(42, estimator)["head"]
    proposals = joint.draw_candidates(head, estimator, h, keys, 16)
    assert proposals.shape == (3, 16, 64)
    for mode in ("sample", "mean"):
        spec = XLAND_MATCHED[f"{estimator}_{mode}16"]

        def infer(h, keys):
            return joint.matched_code(head, spec, h, keys)

        selected = jax.jit(infer)(h, keys)
        # Selection must follow the stored lane key through shuffled PPO minibatches.
        idx = jnp.array([2, 0, 1])
        np.testing.assert_allclose(infer(h[idx], keys[idx]), selected[idx], atol=3e-6)
        if mode == "sample":
            assert ((abs(proposals - selected[:, None]) < 3e-6).all(-1)).any(-1).all()
        else:
            np.testing.assert_allclose(selected, proposals.mean(1), atol=3e-6)


def test_xland_ppo_initialization():
    first = joint.init(42, "fm_sample16")
    for arm in XLAND_MATCHED:
        other = joint.init(42, arm)
        for name in ("actor", "history", "ip"):
            for a, b in zip(jax.tree.leaves(first[name]), jax.tree.leaves(other[name]), strict=True):
                np.testing.assert_array_equal(a, b)


def test_darkpoint_rejects_different_adapter_and_budget():
    from icrl_bench.evaluation.paired_darkpoint import matched_signature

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


def test_xland_joint_report_rejects_training_mismatch(tmp_path):
    import json

    from report_xland_posterior import main

    from icrl_bench.inference.spec import xland_metadata

    methods = list(XLAND_MATCHED)
    for name in methods:
        folder = tmp_path / name / "42"
        folder.mkdir(parents=True)
        cfg = dict(
            arm=name,
            seed=42,
            encoder="teacher",
            batch=128 if name == methods[-1] else 64,
            **xland_metadata(name),
        )
        (folder / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Training conditions"):
        main(tmp_path, methods, [42], joint=True)
