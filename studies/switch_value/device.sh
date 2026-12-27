#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
repo="$PWD"
o=$repo/runs/track_a_1215/switch_value_1217
p=$repo/studies/switch_value
gpu=$1
exp=$2
seed=$3
[[ $gpu =~ ^[0-7]$ && $seed =~ ^4[234]$ ]]
case $exp in
  E13) source runs/track_a_1215/transfer_interventions_1217/env.sh;;
  E14|aa_xland) source runs/track_a_1215/env.sh; cd "$repo";;
  E15|E16) source runs/track_a_1215/alchemy_e11_1217/env.sh;;
  *) exit 2;;
esac
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 7>>"$repo/runs/darkpoint_strict/logs/$uuid.lock"
exec 8>>"$repo/runs/track_a_1215/logs/gpu.$uuid.lock"
exec 9>>"$o/logs/$exp-$seed.lock"
flock -n 7 && flock -n 8 && flock -n 9 || exit 8
[[ "$(nvidia-smi -i "$uuid" --query-gpu=name --format=csv,noheader)" = *V100* ]]
for i in 1 2; do
  test "$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 128
  test -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)"
  sleep 1
done
export CUDA_VISIBLE_DEVICES="$uuid" JAX_PLATFORMS=cuda,cpu TMPDIR="$o/tmp" JAX_COMPILATION_CACHE_DIR="$o/cache"
echo "$(date -Is) $gpu $uuid $exp $seed"
exec "$PY" -u "$p/$exp.py" "$seed"
