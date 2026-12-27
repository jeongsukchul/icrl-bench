"""Matched first-episode evaluation, reporting ID and OOD separately."""

import time

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import to_bytes

from icrl_bench.adaptation.collect import keep
from icrl_bench.adaptation.controller import HypothesisController, NominalController, load_posterior
from icrl_bench.adaptation.runtime import create_env, require_device
from icrl_bench.adaptation.scenarios import make as scenarios
from icrl_bench.artifacts import result, sha


def drive(store, config, *, cpu=False):
    root = store.root
    require_device(cpu)
    worlds, horizon = (2, 6) if cpu else (128, 6144)
    nominal = config.get("controller", "hypothesis") == "nominal"
    model = (
        NominalController(store)
        if nominal
        else HypothesisController(
            store,
            config["reduction"],
            config.get("selection", "h75_high"),
            candidates=config.get("candidates", 5),
        )
    )
    source = config.get("source", "posterior_reference")
    if nominal:
        weights, path = None, None
    elif source == "posterior_reference":
        weights = load_posterior(store)
        path = root / "runs/posterior_reference/best.msgpack"
    else:
        weights, receipt = store.checked_model(source)
        path = root / "runs" / source / "best.msgpack"
        if receipt.get("reference_sha256") != sha(root / "runs/posterior_reference/best.msgpack"):
            raise RuntimeError("AM reference changed since fitting")
        if receipt.get("ensemble_sha256") != sha(root / "runs/cost_observed_ensemble8/best.msgpack"):
            raise RuntimeError("AM cost ensemble changed since fitting")
    before = to_bytes(model.risk.params)
    env = create_env(store, worlds)
    initial, sequence, changes, keys, identity, domains = scenarios(
        env, config["seed"], config["cohort"], worlds=worlds, tiny=cpu
    )

    @jax.jit
    def run():
        def step(carry, t):
            state, active = carry
            switch = active & jnp.any(changes == t, 0)
            physical = jnp.where((t >= changes[1])[:, None], sequence[2], sequence[1])
            state = jax.lax.cond(
                switch.any(),
                lambda s: keep(switch, env.with_dynamics_params(s, physical), s),
                lambda s: s,
                state,
            )
            expected = jnp.where(
                (t >= changes[1])[:, None],
                sequence[2],
                jnp.where((t >= changes[0])[:, None], sequence[1], sequence[0]),
            )
            control_keys = jax.random.split(jax.random.fold_in(keys[5], t), worlds)
            plan = model.plan(weights, state.adaptation_history, state.obs["actor_obs"][:, :98], control_keys)
            state, action, stepkey = jax.lax.optimization_barrier(
                (state, plan["action"], jax.random.fold_in(keys[4], t))
            )
            proposed, out = env.step(state, action, stepkey)
            theta = env.normalize_parameters(state.dynamics_params)
            record = {
                k: plan[k]
                for k in [
                    "action",
                    "choice",
                    "valid",
                    "selected_risk",
                    "expected_risk",
                    "entropy",
                    "entropy_target_met",
                    "ensemble_std",
                    "world_ESS",
                    "clipped_fraction",
                ]
            }
            if not nominal:
                record["theta_proposals"] = plan["theta_proposals"]
                record["candidate_risks"] = plan["risks"]
            if not nominal:
                record.update(
                    probabilities=plan["probabilities"],
                    selected_theta=plan["selected_theta"],
                    reference_action=plan["reference_action"],
                )
            record.update(
                active=active,
                reward=jnp.where(active, out.reward, 0.0),
                collision=jnp.where(active, out.metrics["collision_cost"], 0.0),
                done=active & out.done.astype(bool),
                truncated=active & out.metrics["truncated"].astype(bool),
                physical_changed=switch,
                assignment_error=jnp.max(
                    jnp.where(active[:, None], jnp.abs(state.dynamics_params - expected), 0.0), -1
                ),
                actual_world_OOD=jnp.any(jnp.abs(theta) > 1 + 1e-5, -1),
            )
            return (keep(active, proposed, state), active & ~out.done.astype(bool)), record

        return jax.lax.scan(step, (initial, jnp.ones(worlds, bool)), jnp.arange(horizon))[1]

    folder = store.output(config["name"], cpu=cpu)
    folder.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    raw = jax.device_get(run())
    seconds = time.perf_counter() - started
    assert all(np.isfinite(v).all() for v in raw.values()) and raw["valid"].all()
    assert raw["assignment_error"].max() == 0
    active = raw["active"]
    membership = raw["actual_world_OOD"][active]
    assert (membership if config["cohort"] == "OOD" else ~membership).all()
    collision = (active & (raw["collision"] > 0)).any(0)
    assert (active[:, ~collision].sum(0) == horizon).all(), "Early termination of a collision-free world"
    assert not (raw["truncated"][:-1] & ~collision[None]).any(), "Censored driving result is not a success"
    assert to_bytes(model.risk.params) == before
    if not nominal:
        assert np.abs(raw["theta_proposals"]).max() <= 1 + 1e-6
    np.savez_compressed(
        folder / "driving.npz",
        **raw,
        physical_sequence=np.asarray(sequence),
        change_times=np.asarray(changes),
    )
    heads = 0 if nominal else 8
    result(
        folder,
        config=config,
        cohort=config["cohort"],
        worlds=worlds,
        horizon=horizon,
        collision_events=int(collision.sum()),
        collision_percent=100 * float(collision.mean()),
        mean_Return=float(raw["reward"].sum(0, dtype=np.float64).mean()),
        active_actions=int(active.sum()),
        seconds=seconds,
        active_cost_Q_heads=heads,
        physical_draws_identity=identity,
        domain_sampling=domains,
        ID_OOD_separate=True,
        first_collision_terminal=True,
        survivors_complete_horizon=True,
        noise=False,
        observation_delay=False,
        physical_steering_response_preserved=True,
        raw_sha256=sha(folder / "driving.npz"),
        actor_frozen=True,
        frozen_policy_sha256=sha(root / "data/frozen_params.msgpack"),
        ensemble_sha256=None if nominal else sha(root / "runs/cost_observed_ensemble8/best.msgpack"),
        flow_sha256=None if path is None else sha(path),
        mean_selected_Q=float(raw["selected_risk"][active].mean()),
        mean_neural_ensemble_std=float(raw["ensemble_std"][active].mean()),
        mean_world_ESS=float(raw["world_ESS"][active].mean()),
        discarded_CPU_fixture=cpu,
        controller_family="nominal" if nominal else "physical_hypothesis",
    )
    print("CONTINUOUS_DRIVING_COMPLETED", config["name"], int(collision.sum()), flush=True)
