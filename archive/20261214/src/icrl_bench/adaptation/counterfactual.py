"""Matched simulator branches for validating candidate-action rankings."""

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.adaptation.collect import keep

BRANCH_HORIZONS = (64, 256)
SNAPSHOT_STRIDE = 512
BRANCH_ACTIONS = ("nominal", "dynamics4", "dynamics8_q_middle")
RANK_BRANCH_HORIZONS = (64, 256, 512)
RANK_SNAPSHOT_STRIDE = 64
RANK_SNAPSHOT_LEADS = (64, 256)
RANK_BRANCH_POLICIES = (
    "fm1", "q_min_once", "q_middle_once", "q_max_once", "q_min_repeated", "q_middle_repeated",
)
RANK_WORLD_POLICIES = ("q_min_world_mean", "q_min_independent_world_max", "q_min_true_context")
RANK_ENSEMBLE_POLICIES = ("q_min_head_min", "q_min_head_mean")


def apply_domain_changes(env, state, active, sequence, changes, time):
    changed = active & jnp.any(changes == time, axis=0)
    physical = jnp.where((time >= changes[1])[:, None], sequence[2], sequence[1])
    return jax.lax.cond(
        changed.any(),
        lambda s: keep(changed, env.with_dynamics_params(s, physical), s),
        lambda s: s,
        state,
    )


def matched_branches(env, snapshots, times, sequence, changes, step_key, candidates, nominal_action):
    """Apply one candidate action, then use Nominal with common domain changes and step keys."""

    def at_snapshot(snapshot):
        ((state, active), selection), start = snapshot
        prepared = apply_domain_changes(env, state, active, sequence, changes, start)
        actions, dynamics_score, cost_score = candidates(prepared, start, selection)

        def follow(first_action):
            def step(carry, time):
                current, alive, collided, returns = carry
                current = apply_domain_changes(env, current, alive, sequence, changes, time)
                action = jax.lax.cond(time == start, lambda: first_action, lambda: nominal_action(current))
                following, out = env.step(current, action, jax.random.fold_in(step_key, time))
                collided = collided | (alive & (out.metrics["collision_cost"] > 0))
                returns = returns + jnp.where(alive, out.reward, 0.0)
                return (keep(alive, following, current), alive & ~out.done.astype(bool), collided, returns), None

            carry = (state, active, jnp.zeros_like(active), jnp.zeros(active.shape))
            hits, rewards = [], []
            previous = 0
            for horizon in BRANCH_HORIZONS:
                carry, _ = jax.lax.scan(step, carry, start + jnp.arange(previous, horizon))
                hits.append(carry[2])
                rewards.append(carry[3])
                previous = horizon
            return jnp.stack(hits, axis=-1), jnp.stack(rewards, axis=-1)

        collided, returns = jax.vmap(follow, in_axes=1, out_axes=1)(actions)
        return dict(
            active=active,
            actions=actions,
            dynamics_score=dynamics_score,
            cost_score=cost_score,
            collided=collided,
            returns=returns,
        )

    return jax.lax.map(at_snapshot, (snapshots, times))


def rank_snapshot_pairs(first_collision_steps, horizon, seed):
    """Pair earlier Q-min crash states with randomly chosen survivors at the same time."""
    rng = np.random.default_rng([seed, 78131])
    survivors = np.flatnonzero(first_collision_steps < 0)
    used_controls = {}
    rows = []
    for lane in np.flatnonzero(first_collision_steps >= 0):
        collision = first_collision_steps[lane]
        starts = set()
        for lead in RANK_SNAPSHOT_LEADS:
            start = min(max(collision - lead, 0), horizon - RANK_BRANCH_HORIZONS[-1])
            start = int(start // RANK_SNAPSHOT_STRIDE * RANK_SNAPSHOT_STRIDE)
            controls = used_controls.setdefault(start, set())
            available = np.setdiff1d(survivors, list(controls))
            if start in starts or not len(available):
                continue
            control = int(rng.choice(available))
            starts.add(start)
            controls.add(control)
            rows.append((start, int(lane), lead, True))
            rows.append((start, control, lead, False))
    starts, lanes, leads, near_collision = np.asarray(rows, dtype=np.int32).reshape(-1, 4).T
    return dict(
        start_step=starts,
        source_lane=lanes,
        requested_lead_steps=leads,
        near_collision=near_collision.astype(bool),
        source_first_collision_step=first_collision_steps[lanes],
    )


def q_rank_branches(env, state, active, starts, lane_keys, sequence, changes, ranked, fm1, *, extra_scorers=0):
    """Branch from a noiseless, no-reset environment with each source lane's FM keys."""
    def choices(state, keys, scorer):
        actions, scores = ranked(state, keys, scorer)
        order = jnp.stack(
            [
                jnp.zeros_like(starts),
                scores.argmin(axis=-1),
                jnp.argsort(scores, stable=True, axis=-1)[:, 1],
                scores.argmax(axis=-1),
            ],
            axis=1,
        )
        return jnp.take_along_axis(actions, order[..., None], axis=1), scores, actions, order

    prepared = apply_domain_changes(env, state, active, sequence, changes, starts)
    selected, scores, actions, order = choices(prepared, lane_keys[0], 0)
    policy_count = len(RANK_BRANCH_POLICIES) + extra_scorers
    action_ranks = jnp.asarray((0, 1, 2, 3, 1, 2) + (1,) * extra_scorers)

    def follow(mode):
        choice = action_ranks[mode]
        scorer = jnp.maximum(mode - len(RANK_BRANCH_POLICIES) + 1, 0)

        def rank_first_action():
            options, _, _, indices = choices(prepared, lane_keys[0], scorer)
            return options[:, choice], indices[:, choice]

        first_action, first_index = jax.lax.cond(
            scorer == 0,
            lambda: (selected[:, choice], order[:, choice]),
            rank_first_action,
        )

        def step(carry, offset):
            current, alive, hit_step, rewards = carry
            current = apply_domain_changes(env, current, alive, sequence, changes, starts + offset)
            keys = lane_keys[offset]
            action = jax.lax.cond(
                offset == 0,
                lambda: first_action,
                lambda: jax.lax.cond(
                    mode >= 4,
                    lambda: choices(current, keys, scorer)[0][:, choice],
                    lambda: fm1(current, keys),
                ),
            )
            after, out = env.step(current, action)
            hit = alive & (out.metrics["collision_cost"] > 0)
            hit_step = jnp.where(hit & (hit_step < 0), offset, hit_step)
            rewards = rewards + jnp.where(alive, out.reward, 0)
            return (keep(alive, after, current), alive & ~out.done.astype(bool), hit_step, rewards), None

        carry = (state, active, jnp.full(starts.shape, -1, dtype=jnp.int32), jnp.zeros(starts.shape))
        returns = []
        before = 0
        for horizon in RANK_BRANCH_HORIZONS:
            carry, _ = jax.lax.scan(step, carry, jnp.arange(before, horizon, dtype=jnp.int32))
            returns.append(carry[3])
            before = horizon
        return carry[2], jnp.stack(returns, axis=-1), first_index

    collision_step, returns, first_indices = jax.lax.map(follow, jnp.arange(policy_count))
    return dict(
        first_collision_step=collision_step.T,
        returns=jnp.swapaxes(returns, 0, 1),
        candidate_actions=actions,
        candidate_scores=scores,
        candidate_order=order,
        first_choice_index=first_indices.T,
    )
