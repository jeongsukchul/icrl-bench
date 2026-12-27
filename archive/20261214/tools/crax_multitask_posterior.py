"""Compatibility alias for icrl_bench.pipelines.crax_posterior."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("icrl_bench.pipelines.crax_posterior")
