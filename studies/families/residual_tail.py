"""Compute queued FM outputs ahead of the sequential runner, which skips committed files."""
import sys
from residual_129 import run
run(80,int(sys.argv[1])%100,('FM',))
