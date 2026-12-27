#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
repo=$PWD
base=$repo/runs/track_a_1215
res=$base/latent_value_1218
p=$repo/studies/latent_value
tra=$base/transfer_interventions_1217
gpu=$1
exp=$2
seed=$3
shift 3
[[ $gpu =~ ^[0-7]$ && $seed =~ ^4[23456]$ ]]
case "$exp" in
  E09|E18|check18) source "$tra/env.sh"
       export PYTHONPATH="$tra/estimator:$tra/estimator/code/src:$tra/estimator/code/tools:$PYTHONPATH"
       worker=direction
       if [[ "$exp" == E18 ]]; then worker=handoff; fi
       if [[ "$exp" == check18 ]]; then worker=check_handoff; fi;;
  E17|policy) source "$base/alchemy_e11_1217/env.sh"
       worker=branches
       if [[ "$exp" == policy ]]; then worker=policy; fi;;
  E10|smoke) source "$tra/env.sh"; worker=student;;
  *) exit 2;;
esac
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 7>>"$repo/runs/darkpoint_strict/logs/$uuid.lock"
exec 8>>"$base/logs/gpu.$uuid.lock"
exec 9>>"$res/logs/$exp-$seed.lock"
flock -n 7 && flock -n 8 && flock -n 9 || exit 8
[[ "$(nvidia-smi -i "$uuid" --query-gpu=name --format=csv,noheader)" = *V100* ]]
for i in 1 2; do
  [[ "$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 128 ]] || exit 8
  [[ -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)" ]] || exit 8
  sleep 1
done
export CUDA_VISIBLE_DEVICES="$uuid" JAX_PLATFORMS=cuda,cpu TMPDIR="$res/tmp" JAX_COMPILATION_CACHE_DIR="$res/cache"
echo "$(date -Is) gpu=$gpu $uuid $exp $seed $*"
exec "$PY" -Bu "$p/$worker.py" "$seed" "$@"
