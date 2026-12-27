"""Physical context, exact warm starts, causal Student and PPO/Q integration."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import to_state_dict

from icrl_bench.adaptation.functional import encode, nominal, scalar_cost_matrix
from icrl_bench.adaptation.latent_flow import collect as collect_latent
from icrl_bench.adaptation.latent_flow import evaluate as evaluate_latent
from icrl_bench.adaptation.latent_flow import fit as fit_latent
from icrl_bench.adaptation.latent_flow import load_student
from icrl_bench.pipelines.f1tenth_config import merge
from icrl_bench.env.factory import make_env
from icrl_bench.rma.adapter import MLPAdaptationModule, trim_adapter_history
from icrl_bench.rma.context import (
    centered_simplex_logits,
    expand_teacher_params,
    project_simplex,
    read_vehicle_context_normalization,
    simnorm,
    vehicle_response,
)
from icrl_bench.rma.critics import critic_features, q_value
from icrl_bench.rma.models import LATENT, EnvironmentEncoder
from icrl_bench.rma.student import run as train_student
from icrl_bench.pipelines.f1tenth import create_trainer, run
from tests.test_training import tiny_recipe


class PhysicalContextTests(unittest.TestCase):
    def test_vehicle_response_context_is_causal_and_clears_on_reset(self):
        previous = jnp.zeros(9).at[3].set(4.0).at[5].set(1.0)
        following = previous.at[5].set(1.5).at[2].set(0.05)
        np.testing.assert_allclose(vehicle_response(previous, following, 0.25), [0.0, 5.0, 2.0, 0.2])
        with tempfile.TemporaryDirectory() as directory:
            recipe = merge(
                tiny_recipe(directory, "teacher"),
                {"rma": {"physical_context": True, "vehicle_response_context": True}},
            )
            trainer, _ = create_trainer(recipe, num_envs=2)
            env = trainer.env
            key = jax.random.PRNGKey(52)
            state = env.reset(key)
            self.assertEqual(state.obs["critic_factors"].shape, (2, 20))
            np.testing.assert_array_equal(state.obs["critic_factors"][..., -4:], 0.0)
            raw = state.env_state
            steps = raw.step_count.at[0].set(env.native.env.max_episode_steps)
            state = state._replace(env_state=raw._replace(step_count=steps))
            action = jnp.broadcast_to(jnp.array([0.12, 0.7]), (2, 2))
            following, step = jax.jit(env.step)(state, action, key)
            np.testing.assert_array_equal(step.done, [True, False])
            np.testing.assert_array_equal(following.obs["critic_factors"][0, -4:], 0.0)
            elapsed = env.native.env.timestep * (following.env_state.step_count[1] - state.env_state.step_count[1])
            expected = vehicle_response(state.env_state.x[1], following.env_state.x[1], elapsed)
            np.testing.assert_allclose(following.obs["critic_factors"][1, -4:], expected, atol=2e-5)
            changed = env.with_dynamics_params(following, env.nominal_dynamics_params)
            np.testing.assert_array_equal(
                changed.obs["critic_factors"][..., -4:], following.obs["critic_factors"][..., -4:]
            )
            policy = trainer.networks.policy_network
            weights = trainer.init_state(key).params.policy
            z = policy.apply(weights, changed.obs["critic_factors"], method=policy.encode)
            self.assertEqual(z.shape, (2, LATENT))
            np.testing.assert_allclose(
                encode(dict(policy=dict(teacher=weights)), changed.obs["critic_factors"]), z, atol=2e-6
            )

    def test_simnorm_contexts_match_frozen_inference(self):
        key = jax.random.PRNGKey(80)
        factors = jax.random.normal(key, (4, 16))
        encoder = EnvironmentEncoder(simnorm_dim=8)
        encoder_weights = encoder.init(key, factors)
        history = jax.random.normal(key, (4, 10, 18))
        adapter = MLPAdaptationModule(history_length=10, simnorm_dim=8)
        adapter_weights = adapter.init(key, history)
        policy = dict(teacher=dict(params=dict(encoder=encoder_weights["params"])), adapter=adapter_weights)
        params = dict(policy=policy)
        z = encoder.apply(encoder_weights, factors)
        inferred = adapter.apply(adapter_weights, history)
        np.testing.assert_allclose(encode(params, factors, simnorm_dim=8), z, atol=2e-6)
        np.testing.assert_allclose(nominal(params, history, simnorm_dim=8), inferred, atol=2e-6)
        projected = project_simplex(jnp.array([[8.0, -15.0, -1.0, 1.0, 4.0, 4.0, -3.0, 2.0]]), 4)
        np.testing.assert_allclose(projected, [[1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0]])
        for value in (z, inferred):
            self.assertTrue(np.asarray(value >= 0).all())
            np.testing.assert_allclose(value.sum(-1), 1, atol=2e-6)
            np.testing.assert_allclose(project_simplex(value, 8), value, atol=2e-6)
        logits = centered_simplex_logits(z, 8)
        np.testing.assert_allclose(logits.mean(-1), 0.0, atol=2e-6)
        np.testing.assert_allclose(simnorm(logits, 8), z, atol=2e-6)

    def test_vehicle_context_normalization_preserves_encoder_warm_start(self):
        with tempfile.TemporaryDirectory() as directory:
            recipe = merge(tiny_recipe(directory, "teacher"), {"rma": {"physical_context": True}})
            settings = dict(mean=[0.1 * i for i in range(8)], scale=[0.05 * (1 + i) for i in range(8)])
            normalization = read_vehicle_context_normalization(settings)
            raw, _ = create_trainer(recipe)
            standardized, _ = create_trainer(
                merge(recipe, {"teacher": {"vehicle_context_normalization": settings}})
            )
            key = jax.random.PRNGKey(123)
            initial = raw.init_state(key).params
            target = standardized.init_state(key).params
            weights = expand_teacher_params(
                to_state_dict(initial), target, target_normalization=normalization
            )["policy"]
            x = jax.random.normal(key, (32, 16))
            raw_actor = raw.networks.policy_network
            new_actor = standardized.networks.policy_network
            expected = raw_actor.apply(initial.policy, x, method=raw_actor.encode)
            actual = new_actor.apply(weights, x, method=new_actor.encode)
            np.testing.assert_allclose(actual, expected, atol=2e-6)
            np.testing.assert_allclose(
                encode(dict(policy=dict(teacher=weights), vehicle_context_normalization=settings), x),
                actual,
                atol=2e-6,
            )

    def test_short_history_uses_newest_pairs_and_preserves_critic_window(self):
        key = jax.random.PRNGKey(143)
        long_history = jax.random.normal(key, (2, 50, 18))
        full = MLPAdaptationModule()
        params = full.init(jax.random.fold_in(key, 1), long_history)
        short = MLPAdaptationModule(history_length=10)
        cropped = trim_adapter_history(params, 10)
        self.assertEqual(cropped["params"]["Dense_0"]["kernel"].shape, (180, 256))
        np.testing.assert_allclose(
            short.apply(cropped, long_history[:, -10:]),
            full.apply(params, long_history.at[:, :40].set(0.0)),
            atol=2e-6,
        )
        with tempfile.TemporaryDirectory() as directory:
            recipe = merge(
                tiny_recipe(directory, "teacher"),
                {"rma": {"physical_context": True}, "student": {"history_length": 10}},
            )
            trainer, _ = create_trainer(recipe)
            env = make_env(recipe, trainer.config, num_envs=2, seed=0, mode="student", cross_probability=0.0)
            state = env.reset(key)
            changed = state._replace(adaptation_history=long_history)
            output = env._observation(changed, previous=state.obs).obs
            self.assertEqual(output["actor_obs"].shape, (2, 287))
            np.testing.assert_array_equal(
                output["actor_obs"][:, 98:278], long_history[:, -10:].reshape(2, 180)
            )
            np.testing.assert_array_equal(output["critic_history"], long_history)

    def test_isolation_warm_start_and_causal_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            recipe = tiny_recipe(directory, "teacher")
            old, _ = create_trainer(recipe)
            new, _ = create_trainer(merge(recipe, {"rma": {"physical_context": True}}))
            key = jax.random.PRNGKey(99)
            p8 = old.init_state(key).params
            p16 = new.init_state(key).params
            converted = expand_teacher_params(to_state_dict(p8), p16)
            p16 = p16.replace(**converted)
            policy = new.networks.policy_network
            self.assertEqual(LATENT, 8)
            self.assertEqual(policy.context_dimension, 8)
            self.assertEqual(policy.factor_dimension, 16)
            raw = jax.random.normal(key, (2, 16))
            z = policy.apply(p16.policy, raw, method=policy.encode)
            self.assertEqual(z.shape, (2, 8))
            changed = policy.apply(p16.policy, raw.at[:, 8:].add(0.7), method=policy.encode)
            # Only for the exact warm initialization: new input rows start0.
            np.testing.assert_array_equal(z, changed)
            kernel = p16.policy["params"]["encoder"]["Dense_0"]["kernel"]
            p16.policy["params"]["encoder"]["Dense_0"]["kernel"] = kernel.at[8:].set(0.02)
            changed = policy.apply(p16.policy, raw.at[:, 8:].add(0.7), method=policy.encode)
            self.assertFalse(np.allclose(z, changed))
            p16.policy["params"]["encoder"]["Dense_0"]["kernel"] = kernel
            current = jax.random.normal(key, (2, 98))
            a8 = old.networks.policy_network.apply(p8.policy, jnp.concatenate([current, raw[:, :8]], -1))
            a16 = policy.apply(p16.policy, jnp.concatenate([current, raw], -1))
            for a, b in zip(a8, a16):
                np.testing.assert_allclose(a, b, atol=2e-6)
            history = jax.random.normal(key, (2, 50, 18))
            obs8 = dict(actor_obs=current, critic_factors=raw[:, :8], critic_history=history)
            obs16 = dict(actor_obs=current, critic_factors=raw, critic_history=history)
            action = jnp.tanh(current[:, :2])
            for cost in (False, True):
                np.testing.assert_allclose(
                    q_value(p8, old.networks, obs8, action, cost),
                    q_value(p16, new.networks, obs16, action, cost),
                    atol=2e-6,
                )
            matrix = scalar_cost_matrix(p16.cost_value, current[0], history[0], z, action)
            for i in range(2):
                for j in range(2):
                    x = jnp.concatenate([current[0], z[j], action[i], history[0].reshape(900)])
                    expected = new.networks.cost_value_network.apply(p16.cost_value, x)
                    np.testing.assert_allclose(matrix[i, j], expected, atol=2e-6)

            env = make_env(
                merge(recipe, {"rma": {"physical_context": True}}),
                new.config,
                num_envs=2,
                seed=0,
                mode="student",
                cross_probability=0.0,
            )
            state = env.reset(key)
            hidden = state.env_state.x.at[:, 2].add(0.04).at[:, 7].add(4.0)
            altered = state._replace(env_state=state.env_state._replace(x=hidden))
            recomputed = env._observation(altered, previous=state.obs)
            # Altering only the hidden simulator state must not leak into Student inputs.
            np.testing.assert_array_equal(state.obs["actor_obs"], recomputed.obs["actor_obs"])
            self.assertFalse(np.array_equal(state.obs["critic_factors"], recomputed.obs["critic_factors"]))
            self.assertEqual(state.obs["critic_factors"].shape, (2, 16))
            self.assertEqual(critic_features(p16, new.networks, obs16, action).shape, (2, 1008))

    def test_teacher_student_training(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            recipe = tiny_recipe(directory, "teacher")
            run(recipe, root / "old", updates=1)
            recipe = merge(
                recipe,
                {
                    "rma": {"physical_context": True, "cross_probability": 0.0},
                    "teacher": {
                        "response_coefficient": 0.2,
                        "regularizer": "bounded_sigreg",
                        "coefficient": 0.0001,
                        "probe_count": 8,
                        "projections": 4,
                        "vehicle_context_normalization": dict(mean=[0.1] * 8, scale=[0.2] * 8),
                    },
                },
            )
            trained = run(recipe, root / "split", updates=2, initialize=root / "old/latest.msgpack")
            self.assertEqual(trained.params.policy["params"]["encoder"]["Dense_2"]["bias"].shape, (8,))
            self.assertNotIn("state_encoder", trained.params.policy["params"])
            self.assertEqual(trained.params.policy["params"]["encoder"]["Dense_0"]["kernel"].shape, (16, 256))
            self.assertEqual(trained.params.policy["params"]["motor"]["Dense_0"]["kernel"].shape[0], 106)
            self.assertIn("response_head", trained.params.policy["params"])
            row = json.loads((root / "split/status.json").read_text())
            self.assertGreater(row["context/response_penalty"], 0.0)
            student_options = {"student": {"n_steps": 4, "cross_probability": 0.0}}
            train_student(root / "split", student_options, root / "student", chunks=1)
            student = train_student(
                root / "split",
                student_options,
                root / "student",
                chunks=2,
                resume=root / "student/latest.msgpack",
            )
            self.assertEqual(student.policy["adapter"]["params"]["Dense_2"]["bias"].shape, (8,))
            self.assertTrue(all(np.isfinite(x).all() for x in jax.tree_util.tree_leaves(student)))
            for field in ("value", "cost_value"):
                for copied, original in zip(
                    jax.tree_util.tree_leaves(getattr(student, field)),
                    jax.tree_util.tree_leaves(getattr(trained.params, field)),
                    strict=True,
                ):
                    np.testing.assert_array_equal(copied, original)
            student_result = json.loads((root / "student/result.json").read_text())
            self.assertEqual(student_result["critic_source"], "teacher")
            self.assertFalse(student_result["train_critics"])
            loaded, _ = load_student(root / "student")
            np.testing.assert_allclose(loaded["vehicle_context_normalization"]["scale"], 0.2)
            train_student(
                root / "split",
                {"student": {"n_steps": 4, "cross_probability": 0.0, "history_length": 10}},
                root / "student10",
                chunks=1,
                adapter_init=root / "student/policy.msgpack",
            )
            evaluate_latent(
                root / "student10",
                None,
                None,
                root / "drive10",
                704,
                "ID",
                "nominal",
                worlds=2,
                horizon=8,
                tiny=True,
            )
            drive10 = json.loads((root / "drive10/result.json").read_text())
            self.assertEqual(drive10["adapter_history_length"], 10)
            self.assertEqual(drive10["rollout_history_length"], 10)
            collect_latent(
                root / "student10", root / "pairs10", 701, worlds=2, horizon=8, stride=2, repeats=1, tiny=True
            )
            with np.load(root / "pairs10/pairs.npz") as f:
                self.assertEqual(f["condition"].shape[1], 286)
            fit_latent(
                root / "pairs10",
                root / "fm10",
                702,
                updates=4,
                hidden=(16, 16),
                batch=4,
                student=root / "student10",
                steering_coefficient=0.02,
            )
            evaluate_latent(
                root / "student10",
                root / "pairs10",
                root / "fm10",
                root / "flow_drive10",
                704,
                "ID",
                "sample",
                worlds=2,
                horizon=8,
                steps=2,
                tiny=True,
                fm_action_samples=4,
                fm_hold_noise=True,
                record_steering=True,
            )
            flow_drive10 = json.loads((root / "flow_drive10/result.json").read_text())
            self.assertEqual(flow_drive10["flow_history_length"], 10)
            self.assertEqual(flow_drive10["rollout_history_length"], 10)
            self.assertFalse(flow_drive10["uses_cost_critic"])
            self.assertEqual(flow_drive10["fm_action_samples"], 4)
            self.assertTrue(flow_drive10["fm_hold_noise"])
            with np.load(root / "flow_drive10/outcomes.npz") as saved:
                self.assertEqual(saved["early_steering_delta"].shape, (7, 2))
            collect_latent(
                root / "student", root / "pairs", 701, worlds=2, horizon=8, stride=2, repeats=1, tiny=True
            )
            with np.load(root / "pairs/pairs.npz") as f:
                self.assertEqual(f["c"].shape[1], 16)
                self.assertEqual(f["target_z"].shape[1], 8)
            fit_latent(root / "pairs", root / "fm", 702, updates=4, hidden=(16, 16), batch=4)
            fit_latent(
                root / "pairs",
                root / "steering_fm",
                702,
                updates=4,
                hidden=(16, 16),
                batch=4,
                student=root / "student",
                steering_coefficient=0.02,
            )
            steering_fm = json.loads((root / "steering_fm/result.json").read_text())
            self.assertFalse(steering_fm["actor_updated"])
            self.assertTrue(np.isfinite(steering_fm["validation_endpoint_steering_RMSE"]))
            fm = json.loads((root / "fm/result.json").read_text())
            self.assertEqual(fm["target_dimension"], 8)
            self.assertFalse(fm["encoder_updated"])
            self.assertFalse(fm["post_sampling_encoder_used"])
            evaluate_latent(
                root / "student",
                root / "pairs",
                root / "fm",
                root / "drive",
                703,
                "ID",
                "hardmin5",
                worlds=2,
                horizon=8,
                steps=2,
                tiny=True,
                teacher_critic=root / "split",
            )
            ranked = json.loads((root / "drive/result.json").read_text())
            self.assertEqual(ranked["cost_critic_source"], "teacher")
            self.assertTrue(ranked["uses_cost_critic"])


if __name__ == "__main__":
    unittest.main()
