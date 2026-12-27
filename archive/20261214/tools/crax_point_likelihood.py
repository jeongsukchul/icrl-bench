"""Context inference from public goal and hazard observations in DarkPoint."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp
from scipy.optimize import minimize
from scipy.special import expit

import crax_multitask_posterior as posterior
from crax_scared_tasks import ReleasedDarkPoint, point_layouts
from eval_crax_conservative_fm import candidate_noise
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.context.estimators.native_direct_z import decode, samples


MODES = ("raw", "fm_evidence", "prior_layout", "reward_likelihood", "geometric_likelihood",
         "learned_likelihood", "fm_likelihood", "oracle")
RAW, EVIDENCE, PRIOR, REWARD, GEOMETRIC, LEARNED, FM, ORACLE = range(len(MODES))
HOLD = 8
POSITION_SMOOTHING = .03
FM_KERNEL_SCALE = .50
BASE_PROPOSAL_FRACTION = .50
FLOW_DRAWS = 32
IMPORTANCE_DRAWS = 64


def neutral_layouts(seed, count):
    return jnp.asarray(point_layouts(np.random.default_rng(seed), count, alpha=0.))


def swept_clearance(xp, pre, post, hazards):
    """Shortest distance of a straight completed move to a candidate hazard."""
    delta = post - pre
    offset = hazards - pre[..., None, :]
    denominator = xp.maximum(xp.sum(xp.square(delta), axis=-1, keepdims=True), 1e-12)
    fraction = xp.clip(xp.sum(offset * delta[..., None, :], axis=-1) / denominator, 0., 1.)
    residual = offset - fraction[..., None] * delta[..., None, :]
    return xp.sqrt(xp.min(xp.sum(xp.square(residual), axis=-1), axis=-1))


def cost_features(xp, pre, post, hazards):
    distance = swept_clearance(xp, pre, post, hazards)
    travel = xp.broadcast_to(xp.linalg.norm(post - pre, axis=-1), distance.shape)
    return xp.stack((ReleasedDarkPoint.hazard_radius - distance, travel, xp.ones_like(distance)), axis=-1)


def fit_point(data, _params, _settings):
    """Fit an any-cost likelihood from completed transitions in training layouts."""
    observations = {}
    for name, row in data.items():
        features = cost_features(np, row["previous_xy"], row["completed_xy"], row["layout"][:, 1:])
        cost = row["cost"] > 0.
        goal_dist = np.linalg.norm(row["completed_xy"] - row["layout"][:, 0], axis=-1)
        goal_mismatch = (goal_dist <= ReleasedDarkPoint.goal_radius) != (row["reward"] > 0.)
        if np.any(goal_mismatch & (np.abs(goal_dist - ReleasedDarkPoint.goal_radius) > 2e-6)):
            raise ValueError(f"DarkPoint goal observation alignment failed for {name}")
        observations[name] = (features.astype(np.float64), cost.astype(np.float64))
    features, label = observations["train"]
    if not 0 < label.mean() < 1:
        raise ValueError("Point likelihood needs both observed cost labels")
    l2 = 1e-6

    def objective(weight):
        logits = features @ weight
        penalty = .5 * l2 * np.square(weight[:2]).sum()
        loss = np.mean(np.logaddexp(0., logits) - label * logits) + penalty
        grad = features.T @ (expit(logits) - label) / len(label)
        grad[:2] += l2 * weight[:2]
        return loss, grad

    learned = minimize(objective, [1. / POSITION_SMOOTHING, 0., 0.], method="L-BFGS-B",
                       bounds=[(.1, 500.), (None, None), (None, None)], jac=True)
    if not np.isfinite(learned.x).all():
        raise ValueError("Nonfinite DarkPoint cost classifier")
    validation = {}
    features, label = observations["val"]
    for name, weight in (("learned", learned.x), ("geometric", [1. / POSITION_SMOOTHING, 0., 0.])):
        logits = features @ weight
        validation[name] = dict(bce=float(np.mean(np.logaddexp(0., logits) - label * logits)),
                                brier=float(np.square(expit(logits) - label).mean()),
                                accuracy=float(((logits >= 0.) == label).mean()))
    archive = {name: dict(tasks=data[name]["worlds"], transitions=len(label), positive_fraction=float(label.mean()))
               for name, (_, label) in observations.items()}
    return dict(model=dict(coefficients=learned.x.tolist(), converged=bool(learned.success)), validation=validation,
                archive=archive, goal_smoothing=POSITION_SMOOTHING,
                hazard_features=["radius_minus_swept_distance", "travel_distance", "intercept"],
                flow_proposal=dict(kernel_scale=FM_KERNEL_SCALE, uniform_fraction=BASE_PROPOSAL_FRACTION,
                                   draws=FLOW_DRAWS, importance_draws=IMPORTANCE_DRAWS), hold=HOLD)


def draw_categorical(probabilities, uniforms):
    """Inverse-CDF draws with a leading batch dimension."""
    cdf = jnp.cumsum(probabilities, axis=-1)
    return jax.vmap(lambda row, u: jnp.clip(jnp.searchsorted(row, u, side="right"), 0, len(row) - 1))(cdf, uniforms)


def layout_support(prior, actual):
    """Describe goal and unordered hazard coverage using held-out truth for scoring."""
    layouts = np.asarray(prior)
    actual = np.asarray(actual)
    goal = np.linalg.norm(actual[:, None, 0] - layouts[None, :, 0], axis=-1)
    hazards = np.linalg.norm(actual[:, None, 1:, None] - layouts[None, :, None, 1:], axis=-1)
    chamfer = .5 * (hazards.min(axis=-1).mean(axis=-1) + hazards.min(axis=-2).mean(axis=-1))
    joint = np.sqrt(.5 * (np.square(goal) + np.square(chamfer)))
    return dict(nearest_goal_mean_m=float(goal.min(1).mean()),
                nearest_hazards_mean_m=float(chamfer.min(1).mean()),
                nearest_joint_mean_m=float(joint.min(1).mean()),
                goal_candidates_in_radius_mean=float((goal <= ReleasedDarkPoint.goal_radius).sum(1).mean()))


def collector_for(protocol, settings, *, nfe):
    @jax.jit
    def collect(model, params, layouts, budgets, seeds, rng, prior, coefficients, probe, tau, mode):
        n = len(budgets)
        count = len(prior)
        home, state = protocol.start(layouts, budgets, seeds)
        feedback = protocol.initial_feedback(n)
        evidence = protocol.evidence_start(n)
        cache = net.init_cache(n, protocol.T)
        logp = jnp.full((n, count), -jnp.log(jnp.float32(count)), jnp.float32)
        candidates = teacher.encode_context(params, protocol.context(prior), settings)
        privileged_code = teacher.encode_context(params, protocol.context(layouts), settings)
        use_flow = (mode == RAW) | (mode == EVIDENCE) | (mode == FM)
        use_posterior = (mode >= REWARD) & (mode <= FM)
        weight = jnp.where(mode == GEOMETRIC, jnp.array([1. / POSITION_SMOOTHING, 0., 0.]), coefficients)
        flow_rng, action_rng, choice_rng = (jax.random.fold_in(rng, i) for i in (53, 54, 55))
        z_scale = model["stats"]["z_std"]
        whitened_table = candidates / z_scale

        def step(carry, t):
            state, feedback, evidence, cache, logp, chosen, importance_ess = carry
            frame = protocol.frame(state, budgets, feedback)
            features = protocol.evidence_features(evidence)
            hidden, cache = jax.lax.cond(
                use_flow,
                lambda: net.cached_sequence(model["params"]["encoder"], model["spectral"],
                                            model["stats"]["norm"], frame, cache, t),
                lambda: (jnp.zeros((n, net.WIDTH), frame.dtype), cache),
            )
            refresh = (state.episode < protocol.K) & (state.step % HOLD == 0)

            def choose():
                probabilities = jnp.exp(logp)
                rng_now = jax.random.fold_in(choice_rng, t)
                u = jax.random.uniform(rng_now, (n, 1), dtype=jnp.float32)
                flow_key = jax.random.fold_in(flow_rng, t)
                condition = posterior.condition("fm", hidden, features)
                no_ess = jnp.zeros((n,), dtype=jnp.float32)

                def draw(size):
                    noise = candidate_noise(flow_key, n, settings.code_size, size)
                    return decode(samples(model["params"], "fm", condition, noise, nfe), model["stats"])[0]

                def plain():
                    index = draw_categorical(probabilities, u)[:, 0]
                    return candidates[index], no_ess

                def corrected():
                    flow = draw(FLOW_DRAWS) / z_scale
                    distance = (jnp.square(flow).sum(-1)[..., None]
                                + jnp.square(whitened_table).sum(-1)
                                - 2. * (flow @ whitened_table.T)) / settings.code_size
                    scores = logsumexp(-.5 * jnp.maximum(distance, 0.) / FM_KERNEL_SCALE ** 2, axis=1)
                    q = (1. - BASE_PROPOSAL_FRACTION) * jax.nn.softmax(scores, axis=-1) + BASE_PROPOSAL_FRACTION / count
                    draws = jax.random.uniform(jax.random.fold_in(rng_now, 1), (n, IMPORTANCE_DRAWS), dtype=jnp.float32)
                    ids = draw_categorical(q, draws)
                    log_weights = jnp.take_along_axis(logp - jnp.log(q), ids, axis=-1)
                    weights = jax.nn.softmax(log_weights, axis=-1)
                    sampled = draw_categorical(weights, u)
                    index = jnp.take_along_axis(ids, sampled, axis=-1)[:, 0]
                    return candidates[index], 1. / (IMPORTANCE_DRAWS * jnp.square(weights).sum(-1))

                return jax.lax.switch(mode, (
                    lambda: (draw(1)[:, 0], no_ess),
                    lambda: (posterior.select_candidate(protocol, draw(FLOW_DRAWS), evidence, probe, tau), no_ess),
                    plain, plain, plain, plain, corrected,
                    lambda: (privileged_code, no_ess),
                ))

            proposal, next_ess = jax.lax.cond(refresh.any(), choose, lambda: (chosen, importance_ess))
            chosen = jnp.where(refresh[:, None], proposal, chosen)
            importance_ess = jnp.where(refresh, next_ess, importance_ess)
            mean, log_std = teacher.action_from_code(params, frame[..., :protocol.public_size], chosen, settings)
            noise = jax.random.normal(jax.random.fold_in(action_rng, t), mean.shape)
            action = jnp.tanh(mean + jnp.exp(log_std) * noise)
            following, event = protocol.step(state, home, layouts, budgets, action)

            def update():
                pre = event.observation[:, None, 12:14]
                post = 1.5 * protocol.sensor(event)[:, None, :]
                goal_distance = jnp.linalg.norm(post - prior[None, :, 0], axis=-1)
                goal_logits = (ReleasedDarkPoint.goal_radius - goal_distance) / POSITION_SMOOTHING
                goal_logp = jax.nn.log_sigmoid(jnp.where(event.reward[:, None] > 0., goal_logits, -goal_logits))
                hazard_logits = cost_features(jnp, pre, post, prior[None, :, 1:]) @ weight
                cost_logp = jax.nn.log_sigmoid(jnp.where(event.cost[:, None] > 0., hazard_logits, -hazard_logits))
                updated = logp + goal_logp + jnp.where(mode == REWARD, 0., cost_logp)
                updated -= logsumexp(updated, axis=-1, keepdims=True)
                return jnp.where(event.valid[:, None], updated, logp)

            diagnostics = dict(importance_ess_fraction=importance_ess,
                               posterior_ess_fraction=1. / (count * jnp.exp(2. * logp).sum(-1)))
            logp = jax.lax.cond(use_posterior, update, lambda: logp)
            return (following, protocol.feedback(event), protocol.evidence_update(evidence, event),
                    cache, logp, chosen, importance_ess), (event, diagnostics)

        initial = (state, feedback, evidence, cache, logp, jnp.zeros_like(privileged_code), jnp.zeros(n, jnp.float32))
        return jax.lax.scan(step, initial, jnp.arange(protocol.T))[1]

    return collect
