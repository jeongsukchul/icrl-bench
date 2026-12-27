#!/usr/bin/env bash
# Run a finite, seed-balanced subset of the paired DarkPoint matrix.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CRAX_ROOT:?Set CRAX_ROOT to the directory containing crax}"
: "${PYTHON:?Set PYTHON to the JAX environment interpreter}"
gpu=$1
slot=$2
mkdir -p logs tmp jax_cache
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 9>"logs/$uuid.lock"
flock -n 9 || exit 32
export PYTHONPATH="$PWD/src:$PWD/tools:$CRAX_ROOT"
export CUDA_VISIBLE_DEVICES="$uuid" JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/tmp" JAX_COMPILATION_CACHE_DIR="$PWD/jax_cache"
out=runs/paired_darkpoint
trap 'echo $? > "logs/slot-$slot.exit"' EXIT
common=(--source preparation --output "$out")
"$PYTHON" -u tools/run_paired_darkpoint.py plan "${common[@]}"
while read -r seed arm; do
    folder="$out/seed_$seed/$arm"
    if [[ -f "$folder/complete.json" ]]; then continue; fi
    if [[ "$arm" == "point" || "$arm" == "gaussian" ]]; then
        case "$arm" in point) method=rma_event;; gaussian) method=gaussian;; esac
        [[ -f "$out/models/$method/fit.json" ]] || exit 33
    fi
    [[ $(df -Pk . | awk 'NR==2 {print $4}') -gt 12582912 ]] || exit 34
    if [[ -n $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) ]]; then
        echo "Occupied GPU $uuid, deferring $seed $arm"
        exit 32
    fi
    echo "$(date -Is) starting $seed $arm on $uuid"
    "$PYTHON" -u tools/run_paired_darkpoint.py train "${common[@]}" --seed "$seed" --arm "$arm" >"logs/$seed-$arm.log" 2>&1
done < "logs/slot-$slot.queue"
