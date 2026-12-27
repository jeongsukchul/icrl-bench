"""Portable deterministic RMA Student inference; NumPy only, no actuator calls.

Use ObservationBuilder from the bundled racecar_policy_core for the normalized
96D base observation. Adaptation history is causal and OLDEST to NEWEST.
"""

from __future__ import division

import hashlib
import json
import os

import numpy as np


def finite(value, shape=None):
    value = np.asarray(value, dtype=np.float32)
    if shape is not None and value.shape != shape:
        raise ValueError("Wrong RMA input shape")
    if not np.all(np.isfinite(value)):
        raise ValueError("Non-finite RMA input")
    return value


class RMAStudentPolicy(object):
    def __init__(self, path):
        self.layers = {}
        with np.load(path, allow_pickle=False) as data:
            for group, inputs, outputs in (("adapter", 900, 8), ("motor", 106, 2)):
                count = int(data[group + "_layer_count"])
                layers = []
                size = inputs
                if count < 1:
                    raise ValueError("Empty RMA network")
                for i in range(count):
                    w = finite(data[group + "_kernel_" + str(i)])
                    b = finite(data[group + "_bias_" + str(i)])
                    if w.ndim != 2 or w.shape[0] != size or b.shape != (w.shape[1],):
                        raise ValueError("Invalid RMA weight dimensions")
                    layers.append((w, b))
                    size = w.shape[1]
                if size != outputs:
                    raise ValueError("Wrong RMA network output")
                self.layers[group] = layers

    def _network(self, value, group):
        layers = self.layers[group]
        for i, (w, b) in enumerate(layers):
            value = np.dot(value, w) + b
            if group == "motor":
                value = np.tanh(value)
            elif i < len(layers) - 1:
                # Stable ELU: do not evaluate exp on large positive activations.
                value = np.maximum(value, 0) + np.expm1(np.minimum(value, 0))
        return value

    def predict(self, current, history):
        current = finite(current)
        history = finite(history)
        if current.shape[-1:] != (98,) or history.shape != current.shape[:-1] + (50, 18):
            raise ValueError("Expected current98 and history50x18")
        z = self._network(history.reshape(current.shape[:-1] + (900,)), "adapter")
        return finite(self._network(np.concatenate([current, z], axis=-1), "motor"))


class RMAStudentController(object):
    """Separate proposal from recording the action used in the control step."""

    obs_dim = 96

    def predict(self, base_observation):
        return self.propose(base_observation)

    def __init__(self, policy):
        self.policy = policy
        self.reset()

    def reset(self):
        self.history = np.zeros((50, 18), dtype=np.float32)
        self.previous_action = np.zeros(2, dtype=np.float32)
        self.pending = None

    def propose(self, base_observation):
        if self.pending is not None:
            raise ValueError("Record or cancel the previous proposal first")
        obs = finite(base_observation, (96,))
        action = self.policy.predict(np.concatenate([obs, self.previous_action]), self.history)
        self.pending = (obs[:16].copy(), action.copy())
        return action.copy()

    def record_action(self, action=None):
        if self.pending is None:
            raise ValueError("No pending observation/action pair")
        a = finite(self.pending[1] if action is None else action, (2,))
        if np.any(np.abs(a) > 1):
            raise ValueError("Record a normalized action in[-1,1]")
        pair = np.concatenate([self.pending[0], a])
        self.history = np.concatenate([self.history[1:], pair[None, :]], axis=0)
        self.previous_action = a.copy()
        self.pending = None

    def cancel(self):
        self.pending = None


def load_bundle(directory):
    with open(os.path.join(directory, "contract.json")) as stream:
        contract = json.load(stream)
    if (
        contract.get("contract_version") != 3
        or contract.get("observation_variant") != "rma_student_map_speed_reference_v1"
    ):
        raise ValueError("Wrong RMA contract")
    for name, digest in contract["sha256"].items():
        if os.path.basename(name) != name:
            raise ValueError("Invalid bundle member name")
        with open(os.path.join(directory, name), "rb") as stream:
            actual = hashlib.sha256(stream.read()).hexdigest()
        if actual != digest:
            raise ValueError("RMA bundle checksum mismatch: " + name)
    with open(os.path.join(directory, "base_contract.json")) as stream:
        base = json.load(stream)
    if base.get("contract_version") != 2 or base.get("actor_observation_size") != 96:
        raise ValueError("Wrong base observation contract")
    return RMAStudentPolicy(os.path.join(directory, "actor.npz")), contract, base
