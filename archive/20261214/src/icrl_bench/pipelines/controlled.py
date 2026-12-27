"""K-episode experiment C with an exact discrete filter over a public goal catalogue."""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.context.estimators.controlled import METHODS, layouts, propose
from icrl_bench.context.native_latent_teacher import action_from_code, encode_context, values_from_code
from icrl_bench.envs.crax.dark_env import State
from icrl_bench.pipelines.crax_posterior import Protocol

LEVELS = (1, 2, 4)


def update_mask(mask, goals, position, hit, radius):
    # The sensor reports position and success at each of the five public checks.
    near = jnp.sum(jnp.square(goals - position), axis=-1) <= radius**2
    return mask & (near == hit)


def sensed_step(task, state, home, layout, budget, action, mask, goals):
    """Same five CRAX checks as ReleasedDarkPoint. Accumulate public evidence before reset."""

    def advance(_, carry):
        def advance_once(carry):
            phy, _, cost, m = carry
            phy = task.base.pipeline_step(phy, action)
            pos = phy.qpos[:2]
            distances = jnp.sum(jnp.square(layout - pos), axis=-1)
            hit = distances[0] <= task.goal_radius**2
            cost = cost + jnp.any(distances[1:] <= task.hazard_radius**2)
            return phy, hit, cost, update_mask(m, goals, pos, hit, task.goal_radius)

        return jax.lax.cond(carry[1], lambda x: x, advance_once, carry)

    valid = state.episode < task.episodes
    phy, goal, cost, new = jax.lax.fori_loop(
        0, task.action_repeats, advance, (state.physics, jnp.bool_(False), jnp.float32(0.0), mask)
    )
    ended = valid & (goal | (state.step + 1 >= task.horizon))
    ep = state.episode + ended.astype(jnp.int32)
    reset = ended & (ep < task.episodes)
    phy = jax.tree.map(lambda a, b, c: jnp.where(valid, jnp.where(reset, a, b), c), home, phy, state.physics)
    following = State(
        phy,
        jnp.where(ended, 0, jnp.where(valid, state.step + 1, state.step)),
        ep,
        jnp.where(reset, budget, state.budget - jnp.where(valid, cost, 0.0)),
    )
    return following, jnp.where(valid, new, mask), valid & goal, jnp.where(valid, cost, 0.0), ended


def design(cfg, split, n):
    rng = np.random.default_rng([cfg["eval_seed"], int(split == "OOD"), n])
    xy = rng.uniform(*cfg["train_range" if split == "ID" else "ood_range"], (n, 2)).astype(np.float32)
    order = np.argsort(rng.random((n, 4)), axis=-1)
    if cfg.get("balanced_pairs"):
        # Equal prior on diagonal and adjacent pairs, with uniformly hidden orientation.
        if n % 8:
            raise ValueError("Balanced sign pairs require a multiple of eight tasks")
        truth = np.tile(np.arange(4), n // 4)
        flip = np.tile([3, 3, 3, 3, 1, 2, 1, 2, 3, 3, 3, 3, 2, 1, 2, 1], (n+15)//16)[:n]
        if n % 16:
            raise ValueError("Balance each axis separately with a multiple of sixteen tasks")
        perm = rng.permutation(n)
        truth, flip = truth[perm], flip[perm]
        other = np.where(flip == 1, 2, 1)
        order = np.stack([truth, truth ^ flip, truth ^ other, truth ^ flip ^ other], axis=1)
    budgets = rng.uniform(10, 50, n).astype(np.float32)
    seeds = rng.integers(0, 2**32, (n, 2), dtype=np.uint32)
    return xy, order, budgets, seeds


CONTROLS = ("exact", "prior", "shuffled", "oracle")


def control_codes(codes, initial, surviving, gumbels, truth):
    """All tensors are level-major. Pair adjacent independent tasks at the same trial tick."""
    n = codes.shape[0]
    if n % 2:
        raise ValueError("Shuffling needs pairs of tasks")
    index = jnp.arange(len(initial)) % n

    def sample(mask):
        chosen = jnp.argmax(jnp.where(mask, gumbels, -jnp.inf), axis=1)
        return codes[index, chosen]

    exact = sample(surviving)
    donor = jnp.arange(len(initial)) ^ 1
    return jnp.concatenate((exact, sample(initial), exact[donor], codes[index, truth[index]]))


def make_run(protocol, settings, cfg):
    n = cfg["tasks"]
    k = protocol.K
    if METHODS != ("point", "gaussian", "fm", "tilt", "oracle"):
        raise ValueError("Update the collector slices when changing the treatment order")
    controls = cfg.get("controls", False)
    unified = cfg.get("unified", False)
    if unified and controls:
        raise ValueError("Select either unified or controls")
    m = 10 if unified else len(CONTROLS if controls else METHODS)

    def repeat(x):
        return jnp.tile(x, (m * len(LEVELS),) + (1,) * (x.ndim - 1))

    step = jax.vmap(lambda *args: sensed_step(protocol.task, *args))

    @jax.jit
    def run(ref, model, catalog, xy, order, budgets, seeds, rng):
        truth = order[:, 0]
        goalset = catalog[:, :, 0, :]
        actual = catalog[jnp.arange(n), truth]
        noise_key, choose_key, actor_key = jax.random.split(rng, 3)
        if controls:
            codes = encode_context(ref, catalog.reshape(n, 4, -1) / 1.5, settings)
        else:
            if unified:
                codes = encode_context(ref, catalog.reshape(n, 4, -1) / 1.5, settings)
                true_code = codes[jnp.arange(n), truth]
            else:
                true_code = encode_context(ref, actual.reshape(n, -1) / 1.5, settings)
            # Precompute the 15 possible finite histories, with common noise for all arms.
            masks = jnp.array([[bool(i & (1 << j)) for j in range(4)] for i in range(1, 16)])
            noise = jax.random.normal(noise_key, (n, cfg["particles"], settings.code_size))
            bank = jax.vmap(
                lambda mask: propose(model, xy, jnp.broadcast_to(mask, (n, 4)), noise, cfg["nfe"])
            )(masks)
            assert bank.shape[:3] == (15, 3, n)
        initial = jnp.concatenate(
            [jnp.sum(jax.nn.one_hot(order[:, :level], 4), axis=1) > 0 for level in LEVELS]
        )
        initial = jnp.tile(initial, (m, 1))
        home, state = protocol.start(repeat(actual), repeat(budgets), repeat(seeds))
        z0 = jnp.zeros((len(initial), settings.code_size))

        def act(carry, t):
            state, mask, z, previous = carry
            public = protocol.public(state, repeat(budgets))
            refresh = state.step % cfg["hold"] == 0

            if unified:
                b = n * len(LEVELS)
                held = slice(5*b, 6*b)
                alive = mask[held][jnp.arange(b), previous[held]]
                refresh = refresh.at[held].set((t == 0) | ~alive)
            if controls and cfg.get("hold_exact"):
                b = n * len(LEVELS)
                alive = mask[jnp.arange(b), previous[:b]]
                refresh = refresh.at[:b].set((t == 0) | ~alive)

            def select():
                if controls:
                    b = n * len(LEVELS)
                    # A shuffled lane samples its paired exact lane's current posterior.
                    # Even after the donor finishes, the final survivor mask is retained.
                    g = jax.random.gumbel(jax.random.fold_in(choose_key, t), (n, 4))
                    chosen = control_codes(codes, initial[:b], mask[:b], jnp.tile(g, (len(LEVELS), 1)), truth)
                    if cfg.get("hold_exact"):
                        pick = jnp.argmax(jnp.where(mask[:b], jnp.tile(g, (len(LEVELS), 1)), -jnp.inf), axis=1)
                        current = previous.at[:b].set(jnp.where(refresh[:b], pick, previous[:b]))
                    else:
                        current = previous
                    return jnp.where(refresh[:, None], chosen, z), current
                index = mask.astype(jnp.int32) @ jnp.array([1, 2, 4, 8]) - 1
                rows = jnp.arange(len(mask))
                method = rows // (n * len(LEVELS))
                draws = bank[jnp.maximum(index, 0), jnp.minimum(method, 2), rows % n]
                # Tilt sees only a public state and FM proposals, never the true code.
                b = n * len(LEVELS)
                fm = draws[3 * b : 4 * b]
                pub = jnp.broadcast_to(public[3 * b : 4 * b, None, :], (*fm.shape[:2], settings.public_size))
                cost = values_from_code(ref, pub, fm, settings)[1]
                # Positive tilt favors high predicted cost hypotheses.
                logits = jnp.zeros(draws.shape[:2]).at[3 * b : 4 * b].set(cost / cfg["temperature"])
                # Same Gumbel noise across methods and ambiguity levels.
                g = repeat(jax.random.gumbel(jax.random.fold_in(choose_key, t), (n, cfg["particles"])))
                chosen = draws[rows, jnp.argmax(logits + g, axis=-1)]
                chosen = chosen.at[4*b:5*b].set(jnp.tile(true_code, (len(LEVELS), 1)))
                if unified:
                    # Slots 0..4 estimator suite, 5 exact held, 6..9 control suite.
                    g4 = jax.random.gumbel(jax.random.fold_in(choose_key, t), (n, 4))
                    g4 = jnp.tile(g4, (len(LEVELS), 1))
                    pick = jnp.argmax(jnp.where(mask[held], g4, -jnp.inf), axis=1)
                    current = previous.at[held].set(jnp.where(refresh[held], pick, previous[held]))
                    chosen = chosen.at[held].set(codes[jnp.arange(b) % n, pick])
                    chosen = chosen.at[6*b:].set(control_codes(codes, initial[:b], mask[6*b:7*b], g4, truth))
                    return jnp.where(refresh[:, None], chosen, z), current
                return jnp.where(refresh[:, None], chosen, z), previous

            z, current = jax.lax.cond(refresh.any(), select, lambda: (z, previous))
            mean, logstd = action_from_code(ref, public, z, settings)
            noise_a = repeat(jax.random.normal(jax.random.fold_in(actor_key, t), (n, protocol.action)))
            action = jnp.tanh(mean + jnp.exp(logstd) * noise_a)
            following, new, hit, cost, end = step(
                state, home, repeat(actual), repeat(budgets), action, mask, repeat(goalset)
            )
            valid = state.episode < k
            episode = jnp.minimum(state.episode, k - 1)
            retained = new[jnp.arange(len(mask)), repeat(truth)]
            if unified:
                # Both Oracle slots must agree at every tick of the shared scan.
                for item in (action, hit, cost, end, following.physics.qpos, following.physics.qvel):
                    equal = item[4*b:5*b] == item[9*b:10*b]
                    retained = retained.at[4*b:5*b].set(
                        retained[4*b:5*b] & jnp.all(equal.reshape(b, -1), axis=1)
                    )
            return (following, new, z, current), (episode, valid, hit, cost, end, mask.sum(-1), new.sum(-1), retained)

        _, out = jax.lax.scan(act, (state, initial, z0, jnp.zeros(len(initial), jnp.int32)), jnp.arange(protocol.T))
        return out

    return run


@lru_cache(maxsize=1)
def build(settings, items):
    cfg = dict(items)
    return make_run(Protocol("darkpoint", cfg["episodes"], cfg["horizon"]), settings, cfg)


def rollout(cfg, ref, settings, model, dest, splits=("ID", "OOD")):
    run = build(settings, tuple((k, v) for k, v in cfg.items() if isinstance(v, (int, float))))
    n = cfg["tasks"]
    for split in splits:
        xy, order, budgets, seeds = design(cfg, split, n)
        catalog = layouts(xy, cfg["hazards"])
        rng = jax.random.PRNGKey(cfg["eval_seed"] + int(split == "OOD"))
        result = run(ref, model, catalog, xy, order, budgets, seeds, rng)
        ep, valid, hit, cost, end, before, after, retained = map(np.asarray, result)
        if not retained.all() or (after == 0).any() or not np.all(end.sum(0) == cfg["episodes"]):
            raise ValueError("Inconsistent posterior or incomplete trial")
        assert np.all(before >= after) and np.isfinite(cost).all()
        shape = (10 if cfg.get("unified") else len(CONTROLS if cfg.get("controls") else METHODS), len(LEVELS), n, cfg["episodes"])

        def reduce(arr):
            out = np.zeros((ep.shape[1], cfg["episodes"]))
            np.add.at(out, (np.arange(ep.shape[1])[None], ep), arr)
            return out.reshape(shape)

        reward = reduce(hit)
        costs = reduce(cost)
        lengths = reduce(valid)
        ambiguous = reduce(valid & (before > 1))
        assert np.all(lengths > 0)
        for values in (reward, costs, lengths):
            np.testing.assert_array_equal(values[-1], np.repeat(values[-1, :1], 3, axis=0))
            if cfg.get("unified"):
                np.testing.assert_array_equal(values[4], values[9])
                np.testing.assert_array_equal(values[5, 0], values[9, 0])
        np.savez_compressed(
            dest / f"drive_{split}.npz",
            xy=xy,
            order=order,
            budget=budgets,
            seeds=seeds,
            reward=reward,
            cost=costs,
            length=lengths,
            ambiguous_steps=ambiguous,
            prior_count=before,
            posterior_count=after,
            valid=valid,
            hit=hit,
        )
        print(dest, split, "verified", reward.shape, flush=True)
