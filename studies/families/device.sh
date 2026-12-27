#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1
job=$2
shift 2
[[ "$gpu" =~ ^[0124567]$ && "$job" =~ ^E[0-9]+-[0-9]+$ ]]
for d in "$repo" "$base" "$res" "$base/transfer_interventions_1217"; do
 [[ ! -f $d/STOP && ! -f $d/PAUSE ]] || exit 8
done
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 7>>"$repo/runs/darkpoint_strict/logs/$uuid.lock"
exec 8>>"$base/logs/gpu.$uuid.lock"
exec 9>>"$res/logs/$job.lock"
flock -n 7 && flock -n 8 && flock -n 9 || exit 8
[[ "$(nvidia-smi -i "$uuid" --query-gpu=name --format=csv,noheader)" = *V100* ]]
for i in 1 2; do
 [[ "$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 128 ]] || exit 8
 [[ -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)" ]] || exit 8
 sleep 1
done
export CUDA_VISIBLE_DEVICES="$uuid" JAX_PLATFORMS=cuda,cpu
echo "$(date -Is) $gpu $uuid $job $*"
start=$((gpu*7))
exec taskset -c "$start-$((start+6))" "$PY" -Bu "$p/$1" "${job#*-}" "${@:2}"
