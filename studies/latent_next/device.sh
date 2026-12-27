#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
repo=$PWD
base=$repo/runs/track_a_1215
res=$base/latent_next
p=$repo/studies/latent_next
tra=$base/transfer_interventions_1217
gpu=$1
exp=$2
seed=$3
shift 3
[[ $gpu =~ ^[0-7]$ && $seed =~ ^4[23456]$ ]]
source "$tra/env.sh"
case "$exp" in
  E19) worker=representation;;
  E20) worker=discovery
       export PYTHONPATH="$tra/estimator:$tra/estimator/code/src:$tra/estimator/code/tools:$PYTHONPATH";;
  *) exit 2;;
esac
export PYTHONPATH="$repo/studies/latent_value:$PYTHONPATH"
[[ "$gpu" != 3 ]]
for path in "$base" "$res" "$tra" "$repo"; do
    [[ ! -f "$path/PAUSE" && ! -f "$path/STOP" ]] || exit 8
done
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 7>>"$repo/runs/darkpoint_strict/logs/$uuid.lock"
exec 8>>"$base/logs/gpu.$uuid.lock"
exec 9>>"$res/logs/$exp-$seed-${1:-main}.lock"
flock -n 7 && flock -n 8 && flock -n 9 || exit 8
[[ "$(nvidia-smi -i "$uuid" --query-gpu=name --format=csv,noheader)" = *V100* ]]
for i in 1 2; do
  [[ "$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 128 ]] || exit 8
  [[ -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)" ]] || exit 8
  sleep 1
done
export CUDA_VISIBLE_DEVICES="$uuid" JAX_PLATFORMS=cuda,cpu TMPDIR="$res/tmp" JAX_COMPILATION_CACHE_DIR="$base/latent_value_1218/cache"
echo "$(date -Is) gpu=$gpu $uuid $exp $seed $*"
exec "$PY" -Bu "$p/$worker.py" "$seed" "$@"
