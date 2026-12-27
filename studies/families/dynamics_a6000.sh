#!/bin/bash
set -euo pipefail
umask 077
cd "$HOME/icrl_fixed_20261221"
gpu=$1; arm=$2; id=253; [[ "$arm" =~ ^5[234]$ ]]
[[ "$gpu" =~ ^[123]$ ]]
name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
[[ "$name" == 'NVIDIA RTX A6000' ]]
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
b=runs/track_a_1215/families_1218
mkdir -p "$b"/{logs,tmp,cache} "$b/tmp/$gpu"
exec 6>>"$HOME/.icrl-$uuid.lock"
exec 7>>"$HOME/safe-rl-bench-paired-20261213/logs/$uuid.lock"
exec 8>>"$b/logs/E$id-$arm.lock"
flock -n 6 && flock -n 7 && flock -n 8 || exit 8
for i in 1 2;do
 for d in . "$b" "$HOME/e30_darkpoint_all_1218/$b";do
  [[ ! -e "research/PAUSE_AUTONOMY" && ! -e "$d/STOP" && ! -e "$d/PAUSE" ]] || exit 8
 done
 test -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)" || exit 8
 test "$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 128 || exit 8
 sleep 1
done
export PYTHONPATH="$PWD/studies/families:$PWD/src:$PWD/tools:$HOME/darkpoint_4_20261215/vendor"
export CUDA_VISIBLE_DEVICES="$uuid" JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONNOUSERSITE=1 TMPDIR="$PWD/$b/tmp/$gpu" JAX_COMPILATION_CACHE_DIR="$PWD/$b/cache"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="$HOME/CRAX_DARKPOINT_SCARED_FM_SCRATCH_20261212_0X/.venv/bin/python"
echo "$(date -Is) E$id $arm $gpu $uuid"
exec "$py" -Bu studies/families/dynamics_study.py "$arm" "$id"
