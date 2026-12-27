#!/bin/bash
set -euo pipefail
umask 077
cd "$HOME/e30_darkpoint_all_1218"
P=studies/families
B=runs/track_a_1215/families_1218
gpu=$1
seed=$2
group=$3
case "$gpu" in
2) uuid=GPU-7b7f8098-505e-1656-7bfa-b192ec72f97f;;
3) uuid=GPU-6a1bbbba-4768-cee6-f66a-71d051723b6e;;
*) exit 7;;
esac
[[ "$group" =~ ^(Z|Bridge|Raw|zfit)$ && "$seed" =~ ^4[234]$ ]]
test "$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)" = "$uuid"
exec 8>>"$HOME/safe-rl-bench-paired-20261213/logs/$uuid.lock"
exec 9>>"$B/logs/$group-$seed.lock"
flock -n 8 && flock -n 9 || exit 8
for i in 1 2;do
  test ! -e "$B/STOP" && test ! -e "$B/PAUSE" || exit 8
  test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" || exit 8
  test "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256 || exit 8
  sleep 1
done
mkdir -p "$B/tmp/$gpu" "$B/cache"
export CUDA_VISIBLE_DEVICES="$uuid" JAX_PLATFORMS=cuda,cpu PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/$P:$PWD/tools:$HOME/darkpoint_4_20261215/vendor"
export JAX_COMPILATION_CACHE_DIR="$PWD/$B/cache" TMPDIR="$PWD/$B/tmp/$gpu"
py="$HOME/CRAX_DARKPOINT_SCARED_FM_SCRATCH_20261212_0X/.venv/bin/python"
echo "$(date -Is) gpu $gpu $uuid $group $seed"
if [[ "$group" == zfit ]];then exec "$py" -Bu "$P/e30_train.py" "$seed" zfit;fi
exec "$py" -Bu "$P/e30_play.py" "$seed" "$group"
