import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import from_bytes, to_bytes

from icrl_bench.pipelines.f1tenth_config import load_config
from icrl_bench.rma.student import run as train_student
from icrl_bench.pipelines.f1tenth import create_trainer, freeze_sampler, run

ROOT = Path(__file__).resolve().parents[1]


def tiny_recipe(directory, algorithm="ppo_lag"):
    angle = np.arange(16) * (2 * np.pi / 16)
    path = Path(directory) / "circle.csv"
    np.savetxt(
        path,
        np.column_stack([8 * np.cos(angle), 8 * np.sin(angle), np.full(16, 1.1), np.full(16, 1.1)]),
        delimiter=",",
    )
    recipe = load_config(ROOT / "configs/base.yaml")
    recipe.update(algorithm=algorithm, num_envs=2, checkpoint_every=1, updates=1)
    recipe["environment"].update(map=str(path), max_episode_steps=32)
    recipe["ppo"].update(
        sampler="uniform",
        gmmvi_stabilization=False,
        rollout_length=4,
        minibatch_size=4,
        ppo_epochs=1,
        policy_repeat_steps=1,
        eval_episode_steps=32,
        num_eval_envs=2,
        eval_episodes_per_dynamics=1,
        policy_hidden_layer_sizes=[16] * 3,
        value_hidden_layer_sizes=[16] * 3,
        cost_value_hidden_layer_sizes=[16] * 3,
        lagrangian_min_completed_episodes=1,
        target_kl=None,
        use_ppo_lag=algorithm in {"ppo_lag", "teacher"},
    )
    if algorithm == "teacher":
        recipe.update(
            teacher=dict(
                critic_mode="action_q", n_steps=4, noise_scale=0.25, freeze_log_std=True, regularizer="none"
            )
        )
    if algorithm == "crpo":
        recipe.update(crpo=dict(objective_timing="current_rollout"))
    return recipe


class TrainingTests(unittest.TestCase):
    def test_algorithms_update_and_restore(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            cases = [
                ("ppo", "uniform"),
                ("ppo_lag", "uniform"),
                ("crpo", "uniform"),
                ("ppo_lag", "gmmvi"),
                ("ppo_lag", "reward_cost_gmmvi"),
            ]
            for algorithm, sampler in cases:
                with self.subTest(algorithm=algorithm, sampler=sampler):
                    recipe = tiny_recipe(directory, algorithm)
                    recipe["ppo"].update(
                        sampler=sampler,
                        gmm_components=5,
                        gmmvi_stabilization=sampler != "uniform",
                        sampler_history_batch_multiplier=2,
                    )
                    trainer, seed = create_trainer(recipe)
                    initial = trainer.init_state(jax.random.PRNGKey(seed))
                    step = jax.jit(trainer.training_step)
                    state, metrics = step(initial)
                    restored = from_bytes(initial, to_bytes(state))
                    left, lm = step(state)
                    right, rm = step(restored)
                    self.assertEqual(int(left.update_steps), 2)
                    self.assertEqual(int(left.env_steps), 16)
                    for a, b in zip(jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right)):
                        np.testing.assert_array_equal(a, b)
                    self.assertTrue(all(np.isfinite(float(v)) for v in metrics.values()))
                    self.assertTrue(
                        any(
                            not np.array_equal(a, b)
                            for a, b in zip(
                                jax.tree_util.tree_leaves(initial.params),
                                jax.tree_util.tree_leaves(state.params),
                            )
                        )
                    )
                    if sampler == "reward_cost_gmmvi":
                        source = Path(directory) / "sampler"
                        source.mkdir()
                        (source / "recipe.json").write_text(json.dumps(recipe))
                        (source / "latest.msgpack").write_bytes(to_bytes(state))
                        frozen, _ = create_trainer(tiny_recipe(directory))
                        freeze_sampler(frozen, source)
                        key = jax.random.PRNGKey(31)
                        expected = trainer.sampler.sample(state.sampler_state, key, 2)[0]
                        actual = frozen._sample_training_dynamics(None, key)[0]
                        np.testing.assert_array_equal(actual, expected)
                        self.assertFalse(frozen.sampler_updates_enabled)
                        frozen_state = frozen.init_state(jax.random.PRNGKey(32))
                        after, metrics = jax.jit(frozen.training_step)(frozen_state)
                        self.assertEqual(float(metrics["training/sampler/frozen"]), 1.0)
                        for a, b in zip(
                            jax.tree_util.tree_leaves(frozen_state.sampler_state),
                            jax.tree_util.tree_leaves(after.sampler_state),
                        ):
                            np.testing.assert_array_equal(a, b)

    def test_domain_refresh_preserves_state_and_history(self):
        with tempfile.TemporaryDirectory() as directory:
            recipe = tiny_recipe(directory, "teacher")
            trainer, seed = create_trainer(recipe)
            env = trainer.env
            state = env.reset(jax.random.PRNGKey(seed))
            state, _ = env.step(state, jnp.zeros((2, 2)), jax.random.PRNGKey(seed + 1))
            changed = env.with_dynamics_params(state, env.sample_uniform_params(jax.random.PRNGKey(42)))
            for a, b in zip(
                jax.tree_util.tree_leaves(state.env_state), jax.tree_util.tree_leaves(changed.env_state)
            ):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(state.adaptation_history, changed.adaptation_history)
            np.testing.assert_array_equal(state.previous_action, changed.previous_action)
            self.assertFalse(np.array_equal(state.obs["critic_factors"], changed.obs["critic_factors"]))

    def test_teacher_student_pipeline(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            recipe = tiny_recipe(directory, "teacher")
            recipe["evaluate_every"] = 1
            teacher = run(recipe, root / "teacher", updates=1)
            resumed = run(recipe, root / "teacher", updates=1, resume=root / "teacher/latest.msgpack")
            self.assertEqual(int(resumed.update_steps), 1)
            student = train_student(
                root / "teacher",
                dict(
                    ppo=dict(rollout_length=4, minibatch_size=4),
                    student=dict(chunks=1, n_steps=4, cross_probability=0.0, checkpoint_every=1),
                ),
                root / "student",
            )
            unchanged = train_student(
                root / "teacher",
                dict(
                    ppo=dict(rollout_length=4, minibatch_size=4),
                    student=dict(chunks=1, n_steps=4, cross_probability=0.0, checkpoint_every=1),
                ),
                root / "student",
                resume=root / "student/latest.msgpack",
            )
            for a, b in zip(jax.tree_util.tree_leaves(student), jax.tree_util.tree_leaves(unchanged)):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(student.value["params"]["Dense_0"]["kernel"].shape[0], 1008)
            for a, b in zip(
                jax.tree_util.tree_leaves(teacher.params.policy),
                jax.tree_util.tree_leaves(student.policy["teacher"]),
            ):
                np.testing.assert_array_equal(a, b)
            self.assertTrue((root / "student/policy.msgpack").is_file())
            self.assertTrue(json.loads((root / "student/result.json").read_text())["teacher_frozen"])


if __name__ == "__main__":
    unittest.main()
