"""Compatibility alias for icrl_bench.evaluation.episode_metrics."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("icrl_bench.evaluation.episode_metrics")
