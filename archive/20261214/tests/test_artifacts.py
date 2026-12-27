import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import to_bytes

from icrl_bench.adaptation.dataset import stratified_world_split
from icrl_bench.artifacts import Artifacts, atomic, durable_bytes, sha
from icrl_bench.deployment.bootstrap import load_pinned_flow_bundle as load_flow_bundle
from icrl_bench.deployment.export_flow import export_flow_bundle
from icrl_bench.deployment.export_rma import export_rma_bundle
from icrl_bench.deployment.racecar_policy_core import NumpyPolicy, ObservationBuilder
from icrl_bench.deployment.rma_student_core import load_bundle
from icrl_bench.deployment.export import profile_bundle
from icrl_bench.flow.adjoint import VectorField
from icrl_bench.rl.networks import SamplerPPONetworkParams
from icrl_bench.rma.adapter import MLPAdaptationModule
from icrl_bench.pipelines.f1tenth import create_trainer
from tests.test_training import tiny_recipe


class ArtifactTests(unittest.TestCase):
    def test_world_split_has_collisions_and_no_leakage(self):
        ids = np.repeat(np.arange(32), 3)
        positive = (ids < 16) & (np.tile(np.arange(3), 32) == 1)
        validation = stratified_world_split(ids, positive)
        self.assertFalse(set(ids[validation]) & set(ids[~validation]))
        self.assertGreaterEqual(len(np.unique(ids[validation & positive])), 4)
        self.assertGreaterEqual(len(np.unique(ids[~validation & positive])), 4)
        with self.assertRaises(ValueError):
            stratified_world_split(ids, np.zeros_like(positive))

    def test_frozen_policy_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            durable_bytes(root / "data/frozen_params.msgpack", to_bytes(dict(weight=jnp.ones(2))))
            atomic(
                root / "manifest.json", dict(frozen_policy_sha256=sha(root / "data/frozen_params.msgpack"))
            )
            store = Artifacts(root)
            np.testing.assert_array_equal(store.frozen()["weight"], 1.0)
            (root / "data/frozen_params.msgpack").write_bytes(b"changed")
            with self.assertRaises(RuntimeError):
                store.frozen()

    def test_native_ros_bundle_actor_and_sensor_contract(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            trainer, seed = create_trainer(tiny_recipe(directory))
            state = trainer.init_state(jax.random.PRNGKey(seed))
            profile_bundle(trainer, state.params, root / "native")
            contract = json.loads((root / "native/contract.json").read_text())
            actor = NumpyPolicy(root / "native/actor.npz", expected_size=96)
            observation = np.asarray(state.env_state.obs["actor_obs"])[0]
            expected = trainer.make_policy(state.params, deterministic=True)(
                jnp.asarray(observation), jax.random.PRNGKey(0)
            )[0]
            np.testing.assert_allclose(actor.predict(observation), expected, atol=5e-5)
            with np.load(root / "native/track.npz") as saved:
                track = {k: saved[k] for k in saved.files}
            builder = ObservationBuilder(contract, track)
            x = np.asarray(state.env_state.env_state.x)[0]
            measured = [x[0], x[1], x[4], x[3] * np.cos(x[6]), x[3] * np.sin(x[6]), x[5], 0.5 * (x[7] + x[8])]
            np.testing.assert_allclose(builder.frame(measured), observation[:16], atol=3e-4)

    def test_rma_numpy_bundle_round_trip(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            trainer, seed = create_trainer(tiny_recipe(directory, "teacher"))
            state = trainer.init_state(jax.random.PRNGKey(seed))
            adapter = MLPAdaptationModule().init(jax.random.PRNGKey(1), jnp.zeros((1, 50, 18)))
            params = SamplerPPONetworkParams(
                dict(teacher=state.params.policy, adapter=adapter),
                state.params.value,
                state.params.cost_value,
            )
            durable_bytes(root / "policy.msgpack", to_bytes(dict(params=params)))
            export_rma_bundle(
                root / "policy.msgpack", trainer.env.native, root / "bundle", provenance={}, noise_scale=0.25
            )
            actor, contract, _ = load_bundle(root / "bundle")
            self.assertEqual(contract["adaptation_history_shape"], [50, 18])
            current, history = jnp.ones((2, 98)), jnp.ones((2, 50, 18))
            latent = MLPAdaptationModule().apply(adapter, history)
            expected = jnp.tanh(
                trainer.networks.policy_network.apply(
                    state.params.policy,
                    current,
                    latent,
                    method=trainer.networks.policy_network.act_with_latent,
                )[0]
            )
            np.testing.assert_allclose(actor.predict(current, history), expected, atol=5e-5)

    def test_continuous_bundle_needs_no_bank_or_training_data(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            recipe = tiny_recipe(directory, "teacher")
            recipe["flow"] = dict(hidden=[16, 16], steps=2)
            trainer, seed = create_trainer(recipe)
            state = trainer.init_state(jax.random.PRNGKey(seed))
            adapter = MLPAdaptationModule().init(jax.random.PRNGKey(1), jnp.zeros((1, 50, 18)))
            # Synthetic parameters exercise serialization/selection, not driving performance.
            student = dict(
                policy=dict(teacher=state.params.policy, adapter=adapter),
                value=state.params.value,
                cost_value=state.params.cost_value,
                motor_noise_scale=jnp.asarray(0.25),
            )
            store = Artifacts(root / "study")
            durable_bytes(store.root / "data/frozen_params.msgpack", to_bytes(student))
            atomic(
                store.root / "manifest.json",
                dict(
                    frozen_policy_sha256=sha(store.root / "data/frozen_params.msgpack"),
                    track=trainer.env.track_source,
                ),
            )
            atomic(store.root / "recipe.json", recipe)
            np.savez(store.root / "data/posterior_normalization.npz", mean=np.zeros(998), scale=np.ones(998))
            dataset = {"posterior_normalization.npz": sha(store.root / "data/posterior_normalization.npz")}
            atomic(store.root / "reports/observed_dataset.json", dict(files=dataset))
            flow = VectorField(hidden=(16, 16)).init(
                jax.random.PRNGKey(2), jnp.zeros((1, 998)), jnp.zeros((1, 8)), jnp.zeros((1, 1))
            )
            heads = jax.tree_util.tree_map(lambda x: jnp.stack([x] * 8), state.params.cost_value)
            for name, params in [("posterior_reference", flow), ("cost_observed_ensemble8", heads)]:
                folder = store.output(name)
                durable_bytes(folder / "best.msgpack", to_bytes(params))
                atomic(
                    folder / "result.json",
                    dict(
                        completed=True,
                        checkpoint_sha256=sha(folder / "best.msgpack"),
                        dataset_sha256=dataset,
                        observed_collision_validation=True,
                    ),
                )
            export_flow_bundle(store, trainer.env.native, root / "flow_bundle", candidates=3)
            controller, contract, _ = load_flow_bundle(root / "flow_bundle")
            self.assertTrue(type(controller).__module__.startswith(contract["runtime_package"] + "."))
            self.assertFalse(contract["inference_bank_used"])
            self.assertFalse((root / "flow_bundle/data").exists())
            obs = np.zeros(96, np.float32)
            proposed = controller.propose(obs)
            used = np.clip(proposed, -0.2, 0.2)
            controller.record_action(used)
            np.testing.assert_array_equal(controller.previous_action, used)
            np.testing.assert_array_equal(controller.history[-1, :16], obs[:16])
            self.assertEqual(controller.steps, 1)
            controller.reset()
            self.assertEqual(controller.steps, 0)

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ["torch", "onnx", "onnxruntime"]),
        "ONNX optional dependencies are not installed",
    )
    def test_native_and_student_onnx(self):
        import torch

        from icrl_bench.deployment.export_onnx import export_policy_to_onnx, export_student_to_onnx

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            native, seed = create_trainer(tiny_recipe(directory))
            state = native.init_state(jax.random.PRNGKey(seed))
            export_policy_to_onnx(
                state.params, native.networks, str(root / "native.onnx"), observation_size=96
            )
            teacher, seed = create_trainer(tiny_recipe(directory, "teacher"))
            state = teacher.init_state(jax.random.PRNGKey(seed))
            adapter = MLPAdaptationModule().init(jax.random.PRNGKey(1), jnp.zeros((1, 50, 18)))
            error = export_student_to_onnx(
                dict(teacher=state.params.policy, adapter=adapter), root / "student.onnx"
            )
            self.assertLess(error, 5e-5)


if __name__ == "__main__":
    unittest.main()
