"""Fixed stochastic Student trajectories for bootstrapped cost-Q fitting.

Whole physical worlds, rather than overlapping history rows, define splits.
Only stride32 snapshots are retained. Terminal episodes never auto-reset.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.adaptation.functional import encode, features, motor, nominal
from icrl_bench.adaptation.runtime import create_env, require_device
from icrl_bench.adaptation.scenarios import make as scenarios
from icrl_bench.adaptation.targets import stride_targets
from icrl_bench.artifacts import result, sha


def keep(mask, new, old):
    return jax.tree_util.tree_map(
        lambda n, o: jnp.where(mask.reshape(mask.shape + (1,) * (n.ndim - mask.ndim)), n, o), new, old
    )


def collect(store, cohort, seed, *, cpu=False):
    require_device(cpu)
    params = store.frozen()
    simnorm_dim = store.recipe().get("teacher", {}).get("simnorm_dim")
    worlds, horizon, stride = (2, 8, 2) if cpu else (128, 6144, 32)
    env = create_env(store, worlds)
    initial, sequence, changes, keys, identity, domains = scenarios(
        env, seed, cohort, worlds=worlds, tiny=cpu
    )
    assert not env.native.env.sensor_noise_enabled and env.native.obs_delay_max_steps == 0

    def distribution(state):
        current, history = state.obs["actor_obs"][:, :98], state.adaptation_history
        mean, std = motor(params, current, nominal(params, history, simnorm_dim=simnorm_dim))
        return current, history, mean, std

    def transition(carry, t):
        state, active = carry
        switch = active & jnp.any(changes == t, 0)
        physical = jnp.where((t >= changes[1])[:, None], sequence[2], sequence[1])
        state = jax.lax.cond(
            jnp.any(switch),
            lambda s: keep(switch, env.with_dynamics_params(s, physical), s),
            lambda s: s,
            state,
        )
        current, history, mean, std = distribution(state)
        action = jnp.tanh(mean + jnp.exp(std) * jax.random.normal(jax.random.fold_in(keys[5], t), mean.shape))
        theta = env.normalize_parameters(state.dynamics_params)
        proposed, out = env.step(state, action, jax.random.fold_in(keys[4], t))
        cost = jnp.where(active, out.metrics["collision_cost"], 0.0)
        truncated = active & out.metrics["truncated"].astype(bool)

        details = (cost, active & out.done.astype(bool), truncated, jnp.zeros(worlds))
        return (keep(active, proposed, state), active & ~out.done.astype(bool)), (
            action,
            current,
            history,
            theta,
            active,
            details,
        )

    @jax.jit
    def run():
        def block(carry, b):
            # Apply any domain change at this exact sampled time before recording.
            first, record = transition(carry, b * stride)
            action, current, history, theta, active, details = record
            x = features(current, encode(params, theta, simnorm_dim=simnorm_dim), action, history)
            value = jnp.zeros(worlds)

            def interior(c, offset):
                next_c, r = transition(c, b * stride + offset)
                return next_c, r[-1]

            final, rest = jax.lax.scan(interior, first, jnp.arange(1, stride))
            records = jax.tree_util.tree_map(
                lambda first, remaining: jnp.concatenate([first[None], remaining], 0), details, rest
            )
            return final, (x, value, active, records, theta)

        final, saved = jax.lax.scan(block, (initial, jnp.ones(worlds, bool)), jnp.arange(horizon // stride))
        state, active = final
        current, history, _, _ = distribution(state)
        last = jnp.zeros(worlds)
        return saved, last

    started = time.perf_counter()
    saved, last = jax.device_get(run())
    x, values, active, records, theta = saved
    costs, done, truncated, timeout = [v.reshape(horizon, worlds) for v in records]
    gamma = 0.9999
    targets = stride_targets(
        costs,
        np.concatenate([values, last[None]], 0),
        done,
        truncated,
        timeout,
        stride=stride,
        n_steps=1024,
        gamma=gamma,
    )
    start = np.arange(0, horizon, stride)
    slots = np.broadcast_to(np.arange(worlds)[None], active.shape)
    validation = slots % 4 == 0
    folder = store.output(f"{cohort}_seed{seed}", "data", cpu=cpu)
    folder.mkdir(parents=True, exist_ok=False)
    arrays = dict(
        features=x[active].astype(np.float32),
        validation=validation[active],
        world_slot=slots[active],
        sampled_time=np.broadcast_to(start[:, None], active.shape)[active],
        theta=theta[active].astype(np.float32),
    )
    arrays.update({k: v[active] for k, v in targets.items()})
    arrays["target"] = arrays["target"].astype(np.float32)
    np.savez_compressed(folder / "samples.npz", **arrays)
    assert np.isfinite(arrays["features"]).all() and np.isfinite(arrays["target"]).all()
    result(
        folder,
        cohort=cohort,
        seed=seed,
        samples=len(arrays["target"]),
        training_rows=int((~arrays["validation"]).sum()),
        validation_rows=int(arrays["validation"].sum()),
        world_split="world_slot mod4==0 held out entirely; overlapping histories remain in one split",
        target="Observed up-to1024-step gamma0.9999 collision return; incomplete survivor tails are excluded downstream",
        target_gamma=gamma,
        target_n_steps=1024,
        target_lambda=None,
        truncated_episodes=int(truncated.any(0).sum()),
        censored_target_rows=int(arrays["censored"].sum()),
        mean_observed_return=float(arrays["observed_return"].mean()),
        mean_bootstrap_return=float(arrays["bootstrap_return"].mean()),
        frozen_policy_sha256=sha(store.root / "data/frozen_params.msgpack"),
        actor_frozen=True,
        policy="Original stochastic Student; no execution-context interventions",
        motor_noise_scale=float(params["motor_noise_scale"]),
        motor_noise_semantics="clipped learned motor log_std + log(explicit scale); archives used raw motor log_std",
        physical_draws_identity=identity,
        domain_sampling=domains,
        raw_collision_events=int((costs > 0).any(0).sum()),
        new_simulator_actions=worlds * horizon,
        requested_horizon=horizon,
        stride=stride,
        seconds=time.perf_counter() - started,
        discarded_CPU_fixture=cpu,
        collector_sha256=sha(__file__),
    )
    print("CONTINUOUS_CRITIC_DATA_READY", cohort, seed, len(arrays["target"]), flush=True)
