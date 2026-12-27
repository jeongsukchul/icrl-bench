#!/bin/bash
# 2026-12-26: frozen true-goal controller + learned estimator (orig_latent.py --frozen 1) inside the original ASTEROID code, original configs, seeds 42-44.
# One run per GPU on 4 5 6 7 0 1; each waits while its GPU has a compute process. GPU 3 is never used.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
gpus=(4 5 6 7 0 1); n=0
for cfg in navigation-episodic darkroom-easy; do for s in 42 43 44; do g=${gpus[$n]}; n=$((n+1))
  nohup setsid bash -c 'here=$1; g=$2; cfg=$3; s=$4
    until [ -f "$work/orig/asteroid/results/truez/truez-$cfg-seed$s/final_model.pth" ] && [ -z "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader) WANDB_MODE=disabled MPLBACKEND=Agg
    export PYTHONPATH=$work/orig/asteroid TMPDIR=$work/tmp OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    cd "$work/orig/asteroid"; tic=$(date +%s)
    "$work/orig/venv/bin/python" -u "$here/orig_latent.py" --config configs/$cfg.yaml --seed "$s" --frozen 1 || echo "FAILED frozen $cfg $s"
    echo "orig frozen $cfg $s done in $(( $(date +%s) - tic )) s"; echo "worker $g done"' _ "$here" "$g" "$cfg" "$s" > "$work/out/logs/orig4_$g.log" 2>&1 < /dev/null &
done; done
echo queued
