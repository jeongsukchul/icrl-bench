#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1
arm=$2-$3
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $(nvidia-smi -i "$uuid" --query-gpu=name --format=csv,noheader) == Tesla*V100* ]]
exec 8>>"$repo/runs/darkpoint_strict/logs/$uuid.lock"
exec 9>>"$HOME/.icrl-$uuid.lock"
exec 7>>"$res/checks/E48-$arm.lock"
flock -n 7 && flock -n 8 && flock -n 9 || exit 32
for i in 1 2; do
 [[ -z $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) ]] || exit 32
 [[ $(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits) -lt 128 ]] || exit 32
 sleep 1
done
export CUDA_VISIBLE_DEVICES="$uuid" JAX_PLATFORMS=cuda,cpu
export JAX_COMPILATION_CACHE_DIR="$res/tmp/e47-cache"
echo "$(date -Is) $arm gpu=$gpu $uuid"
exec "$PY" -u "$p/e48_eval.py" "$2" "$3"
