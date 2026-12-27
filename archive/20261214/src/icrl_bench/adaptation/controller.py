"""History-conditioned physical hypotheses, high-cost tilting, then motor execution.

All hypothesis risks use the SAME nominal action. The hypothesis changes the
world-context input of Q, never the action input used to define that risk.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.adaptation.critic import candidate_predictions
from icrl_bench.adaptation.functional import aggregate_heads, encode, motor, nominal
from icrl_bench.flow.adjoint import AdjointConfig, VectorField
from icrl_bench.flow.boltzmann import entropy_boltzmann
from icrl_bench.flow.integrators import sample_heun_ode
from icrl_bench.flow.robust import kl_worst_weights

SIGMA0 = 0.26068825889232994


def load_posterior(store):
    parameters, receipt = store.checked_model("posterior_reference")
    store.verify_dataset(receipt)
    return parameters


class HypothesisRisk:
    def __init__(self, store, reduction):
        assert reduction in ["min", "mean"]
        self.params, self.reduction = store.frozen(), reduction
        self.simnorm_dim = store.recipe().get("teacher", {}).get("simnorm_dim")
        self.heads, receipt = store.checked_model("cost_observed_ensemble8")
        store.verify_dataset(receipt)
        if not receipt.get("observed_collision_validation"):
            raise ValueError("Critic validation must contain observed collisions")

    @classmethod
    def from_parameters(cls, parameters, heads, reduction, *, simnorm_dim=None):
        if reduction not in {"min", "mean"}:
            raise ValueError("Ensemble reduction must be min or mean")
        self = cls.__new__(cls)
        self.params, self.heads, self.reduction = parameters, heads, reduction
        self.simnorm_dim = simnorm_dim
        return self

    def reference_action(self, history, current):
        z = nominal(self.params, history, simnorm_dim=self.simnorm_dim)
        return jnp.tanh(motor(self.params, current, z)[0])

    def score(self, history, current, theta):
        action = jax.lax.stop_gradient(self.reference_action(history, current))
        contexts = encode(self.params, theta, simnorm_dim=self.simnorm_dim)
        heads = candidate_predictions(self.heads, current, history, contexts, action[None])[:, 0]
        cost = aggregate_heads(heads, self.reduction)
        valid = jnp.isfinite(heads).all() & jnp.isfinite(theta).all() & (jnp.abs(theta) <= 1 + 1e-6).all()
        return cost, valid, heads.std(0).mean()

    def endpoint(self, history, current, theta):
        cost, valid, _ = self.score(history, current, theta[None])
        # Pinned LASER minimizes an energy. Negative cost therefore raises cost
        # of plausible WORLD hypotheses, with nominal action held fixed.
        return -cost[0], valid


class HypothesisController:
    def __init__(self, store, reduction, selection="h75_high", *, candidates=5):
        root = store.root
        if candidates < 1:
            raise ValueError("At least one hypothesis required")
        objective = HypothesisRisk(store, reduction)
        with np.load(root / "data/posterior_normalization.npz") as f:
            mean, scale = jnp.asarray(f["mean"]), jnp.asarray(f["scale"])
        self._initialize(objective, mean, scale, store.recipe().get("flow", {}), selection, candidates)

    def _initialize(self, objective, mean, scale, options, selection, candidates):
        if candidates < 1 or selection not in {"random", "h75_high", "action_h75_low"}:
            raise ValueError("Invalid hypothesis selection or candidate count")
        if mean.shape != (998,) or scale.shape != (998,) or not bool(jnp.all(scale > 0)):
            raise ValueError("Expected998D positive observable feature normalization")
        self.candidates = int(candidates)
        self.objective = objective
        self.risk = SimpleNamespace(params=objective.params)
        self.selection, self.reduction = selection, objective.reduction
        self.field = VectorField(hidden=tuple(options.get("hidden", [512] * 4)))
        self.cfg = AdjointConfig(steps=int(options.get("steps", 64)), sigma0=SIGMA0)
        self.mean, self.scale = mean, scale
        self.plan = jax.jit(jax.vmap(self.one, in_axes=(None, 0, 0, 0)))

    @classmethod
    def from_parameters(
        cls,
        parameters,
        heads,
        mean,
        scale,
        *,
        reduction="mean",
        selection="h75_high",
        candidates=5,
        options=None,
        simnorm_dim=None,
    ):
        self = cls.__new__(cls)
        self._initialize(
            HypothesisRisk.from_parameters(parameters, heads, reduction, simnorm_dim=simnorm_dim),
            mean,
            scale,
            options or {},
            selection,
            candidates,
        )
        return self

    def condition(self, history, current):
        return (
            jnp.concatenate([history.reshape(history.shape[:-2] + (900,)), current], -1) - self.mean
        ) / self.scale

    def one(self, weights, history, current, key):
        theta, raw = sample_heun_ode(
            lambda c, x, t: self.field.apply(weights, c, x, t),
            jnp.broadcast_to(self.condition(history, current), (self.candidates, 998)),
            jax.random.fold_in(key, 171501),
            self.cfg,
        )
        params = self.objective.params
        current_batch = jnp.broadcast_to(current, (self.candidates, 98))
        contexts = encode(params, theta, simnorm_dim=self.objective.simnorm_dim)
        actions = jnp.tanh(motor(params, current_batch, contexts)[0])
        costs, valid, spread = self.objective.score(history, current, theta)
        if self.selection == "random":
            lp = jnp.full((self.candidates,), -jnp.log(float(self.candidates)))
            entropy = jnp.log(float(self.candidates))
            feasible = jnp.asarray(True)
        elif self.selection == "h75_high":
            lp, entropy, feasible = entropy_boltzmann(-costs, 0.75)
        else:
            # Matched action-proposal control: same posterior samples, same Q,
            # but lower worst-world action cost instead of higher hypothesis cost.
            heads = candidate_predictions(self.objective.heads, current, history, contexts, actions)
            scores = aggregate_heads(heads, self.reduction)
            worst = kl_worst_weights(
                scores, jnp.full((1, self.candidates), -jnp.log(float(self.candidates))), 0.1
            )
            costs = (worst.weights * scores).sum(-1)
            valid &= worst.valid.all() & (worst.kl <= 0.1 + 2e-5).all()
            lp, entropy, feasible = entropy_boltzmann(costs, 0.75)
        choice = jax.random.categorical(jax.random.fold_in(key, 171502), lp)
        valid &= jnp.isfinite(actions).all() & jnp.isfinite(lp).all()
        return dict(
            action=actions[choice],
            choice=choice,
            valid=valid,
            selected_risk=costs[choice],
            expected_risk=(jnp.exp(lp) * costs).sum(),
            entropy=entropy,
            entropy_target_met=feasible,
            theta_proposals=theta,
            selected_theta=theta[choice],
            probabilities=jnp.exp(lp),
            reference_action=self.objective.reference_action(history, current),
            risks=costs,
            ensemble_std=spread,
            world_ESS=jnp.asarray(float(self.candidates)),
            clipped_fraction=(jnp.abs(raw) > 1).mean(),
        )


class NominalController:
    """The original RMA motor requires no posterior or cost-critic artifacts."""

    def __init__(self, store):
        self.risk = SimpleNamespace(params=store.frozen())
        self.simnorm_dim = store.recipe().get("teacher", {}).get("simnorm_dim")
        self.plan = jax.jit(jax.vmap(self.one, in_axes=(None, 0, 0, 0)))

    def one(self, weights, history, current, key):
        latent = nominal(self.risk.params, history, simnorm_dim=self.simnorm_dim)
        action = jnp.tanh(motor(self.risk.params, current, latent)[0])
        return dict(
            action=action,
            choice=jnp.asarray(0),
            valid=jnp.isfinite(action).all(),
            selected_risk=jnp.asarray(0.0),
            expected_risk=jnp.asarray(0.0),
            entropy=jnp.asarray(0.0),
            entropy_target_met=jnp.asarray(True),
            ensemble_std=jnp.asarray(0.0),
            world_ESS=jnp.asarray(0.0),
            clipped_fraction=jnp.asarray(0.0),
        )
