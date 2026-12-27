"""The same eight cost-Q MLPs, with sigmoid discounted-collision predictions."""

import jax

from icrl_bench.adaptation.functional import candidate_cost_heads, cost_heads


def predictions(parameters, features):
    return jax.nn.sigmoid(cost_heads(parameters, features))


def candidate_predictions(parameters, current, history, contexts, actions):
    return jax.nn.sigmoid(candidate_cost_heads(parameters, current, history, contexts, actions))
