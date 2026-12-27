#!/bin/bash
set -euo pipefail
umask 077
source "$(dirname "$0")/env.sh"
gpu=$1
exp=E22check
seed=$2
shift 2
[[ $gpu =~ ^[0124567]$ && $seed =~ ^4[23456]$ ]]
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
exec "$PY" -Bu "$p/check_replay.py" "$seed" "$@"
