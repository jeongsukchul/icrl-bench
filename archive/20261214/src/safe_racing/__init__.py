"""Legacy imports for existing launchers and serialized Python objects.

Load each submodule under its canonical name so mutable JAX model configuration
and Python class identity stay shared across old and new imports.
"""

import sys
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader

from icrl_bench import __version__ as __version__

_MOVED = {
    "train": "pipelines.f1tenth",
    "config": "pipelines.f1tenth_config",
    "export": "deployment.export",
    "belief_flow": "context.estimators.belief_flow",
    "belief_ppo": "learners.ppo.belief_ppo",
    "continuous_icrl": "envs.f1tenth.continuous_icrl",
    "dark_ant": "envs.crax.dark_ant",
    "dark_env": "envs.crax.dark_env",
    "dark_learning": "pipelines.dark_learning",
    "dark_racecar": "envs.f1tenth.dark_racecar",
    "dark_rma": "pipelines.dark_rma",
    "explicit_icrl": "imitation.explicit_icrl",
    "joint_scared": "learners.scared.joint",
    "latent_consistency": "imitation.latent_consistency",
    "likelihood_context": "inference.evidence.likelihood_context",
    "mppi": "controllers.mppi",
    "native_direct_z": "context.estimators.native_direct_z",
    "native_interaction_evidence": "inference.evidence.native_interaction_evidence",
    "native_latent_teacher": "context.native_latent_teacher",
    "native_posterior_ppo": "learners.ppo.native_posterior_ppo",
    "native_public_dynamics": "inference.evidence.native_public_dynamics",
    "point_embedding": "context.point_embedding",
    "scared_learner": "learners.scared.learner",
    "scared_model": "learners.scared.model",
    "velocity_ppo": "learners.ppo.velocity_ppo",
    "velocity_trial": "envs.crax.velocity_trial",
}


def _canonical(fullname):
    relative = fullname.removeprefix("safe_racing.")
    return "icrl_bench." + _MOVED.get(relative, relative)


class _LegacyImport(MetaPathFinder, Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("safe_racing."):
            spec = find_spec(_canonical(fullname))
            if spec is not None:
                return spec_from_loader(
                    fullname, self, origin=spec.origin, is_package=spec.submodule_search_locations is not None
                )
        return None

    def exec_module(self, module):
        name = module.__name__
        sys.modules[name] = import_module(_canonical(name))

    def get_code(self, fullname):
        # Support launchers that still use python -m safe_racing.train.
        name = _canonical(fullname)
        return find_spec(name).loader.get_code(name)


if not any(type(x).__module__ == __name__ for x in sys.meta_path):
    sys.meta_path.insert(0, _LegacyImport())
