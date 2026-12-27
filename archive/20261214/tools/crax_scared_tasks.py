"""Compatibility alias for icrl_bench.envs.crax.scenarios."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("icrl_bench.envs.crax.scenarios")
