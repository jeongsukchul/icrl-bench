set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
repo=$PWD
base=$repo/runs/track_a_1215
res=$base/families_1218
p=$repo/studies/families
export PY=$HOME/miniconda3/envs/f1/bin/python
export PYTHONPATH="$p:$repo/src:$repo/tools:$repo/../gym-f1/runs/CRAX_MULTITASK_20M_20261208/code/vendor:$res/deps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$res/tmp" TMP="$res/tmp" TEMP="$res/tmp" WANDB_CACHE_DIR="$res/tmp" JAX_COMPILATION_CACHE_DIR="$base/latent_value_1218/cache"
