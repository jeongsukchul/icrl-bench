"""PyTorch SCARED critic and the released CRAX protocol."""

import torch
from amago.nets.actor_critic import NCritics
from torch.utils.checkpoint import checkpoint

from crax_scared_tasks import (
    POINT_EXAMPLE_BUDGET, POINT_OOD_ALPHA, POINT_TRAIN_ALPHA, POINT_BUDGET,
    TRAIN_WORLDS, UPDATES_PER_EPOCH, VELOCITY_BUDGET, VELOCITY_LIMITS, ReleasedDarkPoint,
    evaluation_cohorts, point_layouts, scenario_parameters, scenarios, target_updates,
)


class CheckpointedCritics(NCritics):
    """Keep the full learner batch while recomputing the MLPs in smaller groups."""

    def critic_network_forward(self, state, action, log_dict=None):
        forward = super().critic_network_forward
        if log_dict is not None:
            return forward(state, action, log_dict=log_dict)
        outputs = []
        for start in range(0, state.shape[0], 8):
            states = state[start:start + 8]
            actions = action[:, start:start + 8]
            if torch.is_grad_enabled():
                values = checkpoint(forward, states, actions, use_reentrant=False)
            else:
                values = forward(states, actions)
            outputs.append(values)
        return torch.cat(outputs, dim=1)
