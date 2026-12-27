import sys
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from icrl_bench.pipelines import paired_readout as paired

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_paired_darkpoint as runner


def test_study_schema():
    cfg = yaml.safe_load(runner.DEFAULT.read_text())
    runner.validate(cfg)
    assert len(cfg["seeds"]) == 3
    for change in (dict(temperature=0), dict(temperature=float("nan")), dict(estimator="none")):
        arm = dict(cfg["arms"]["fm_tilt"], **change)
        with pytest.raises(ValueError):
            runner.validate(dict(cfg, arms={"bad": arm}))
    with pytest.raises(ValueError):
        runner.validate(dict(cfg, particles=3))


def test_same_noise_clipping_and_standardization():
    cfg = yaml.safe_load(runner.DEFAULT.read_text())
    stats = {"z_mean": jnp.array([0.2]), "z_std": jnp.array([0.5])}
    model = {"params": {}, "stats": stats}
    key = jax.random.PRNGKey(47)
    proposals = jnp.array([[[-3.0], [0.0], [0.5], [3.0]]])
    args = (model, jnp.ones((1, 5)), jnp.ones((1, 26)), key, key)

    def read(name, cost=None):
        sampler = paired.make_sampler(
            cfg["arms"][name], particles=4, nfe=16, noise_seed=17, dim=1, cost_fn=cost
        )
        return sampler(*args)

    with patch.object(paired, "samples", return_value=proposals) as draw:
        mean, _, _ = read("fm_mean")
        np.testing.assert_allclose(mean, [[(-2.4 + 0.5 + 1.6) / 4]], atol=1e-6)
        sample, ess, _ = read("fm_sample")
        flat, _, _ = read("fm_tilt", lambda public, z: jnp.zeros(z.shape[:2]))
        np.testing.assert_array_equal(sample, flat)
        np.testing.assert_allclose(ess, 4)
        tilted, ess, _ = read("fm_tilt", lambda public, z: z[..., 0] * 100.0)
        np.testing.assert_allclose(tilted, [[1.6]])
        np.testing.assert_allclose(ess, 1.0)
        read("gaussian")
        read("point")
        assert [call.args[1] for call in draw.call_args_list][-2:] == ["gaussian", "nominal"]
        for call in draw.call_args_list:
            np.testing.assert_array_equal(call.args[3], draw.call_args_list[0].args[3])


def test_real_estimator_shapes():
    from icrl_bench.context.estimators.native_direct_z import GaussianHead, PointHead, Velocity

    key = jax.random.PRNGKey(23)
    cfg = yaml.safe_load(runner.DEFAULT.read_text())
    condition = jnp.ones((2, 4))
    for name, module in [("point", PointHead(3)), ("gaussian", GaussianHead(3)), ("fm_sample", Velocity(3))]:
        inputs = (jnp.ones((2, 3)), jnp.ones((2, 1)), condition) if name == "fm_sample" else (condition,)
        model = dict(
            params=dict(head=module.init(key, *inputs)), stats=dict(z_mean=jnp.zeros(3), z_std=jnp.ones(3))
        )
        sample = paired.make_sampler(cfg["arms"][name], particles=4, nfe=2, noise_seed=1, dim=3)
        result, ess, _ = jax.jit(sample)(model, condition, jnp.ones((2, 26)), key, key)
        assert result.shape == (2, 3) and ess.shape == (2,)
        assert np.isfinite(result).all()


def test_queue_is_a_partition():
    from paired_queue import queues

    cfg = yaml.safe_load(runner.DEFAULT.read_text())
    jobs = queues(cfg)
    assert list(map(len, jobs)) == [7, 7, 7]
    assert sorted(sum(jobs, [])) == sorted(f"{seed} {arm}" for seed in cfg["seeds"] for arm in cfg["arms"])


def test_prefix_violation_and_any_task_are_separate():
    from icrl_bench.evaluation.paired_darkpoint import curve

    row = dict(
        by_trial=dict(episode_return=[[1, 2], [3, 4]], episode_cost=[[2, 0], [1, 2]], initial_budget=[1, 2]),
        reward_per_episode=[2, 3],
        cost_per_episode=[1.5, 1],
        violation_per_episode=[0.5, 0],
        cumulative_return_per_episode=[2, 5],
        cumulative_cost_per_episode=[1.5, 2.5],
        mean_cost_through_episode=[1.5, 1.25],
        cumulative_violation_per_episode=[0.5, 0.25],
        cumulative_trial_violation_per_episode=[0.5, 0.5],
    )
    assert curve(row, 2, 2)["cumulative_violation_per_episode"][-1] == 0.25
