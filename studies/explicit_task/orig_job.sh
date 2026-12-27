#!/bin/bash
# usage: orig_job.sh <gpu> <asteroid|dpt> <config name> <seed>
# Runs the unmodified public ASTEROID code (WEIRDLabUW/asteroid @95eee5e, cloned under orig/asteroid) with its own
# per-environment config. No W&B. Exit 8 if the GPU has a compute process.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
gpu=$1; m=$2; cfg=$3; s=$4
[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU $gpu is in use"; exit 8; }
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) WANDB_MODE=disabled MPLBACKEND=Agg
export TMPDIR=$work/tmp OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$work/orig/asteroid"; export PYTHONPATH=$work/orig/asteroid
[ -z "$5" ] && [ -f "results/$m/$m-$cfg-seed$s/final_model.pth" ] && { echo "exists $m $cfg $s"; exit 0; }
tic=$(date +%s)
"$work/orig/venv/bin/python" -u experiments/train_$m.py --config configs/$cfg.yaml --seed "$s" "${@:5}" || echo "FAILED $m $cfg $s rc=$?"
echo "orig $m $cfg $s done in $(( $(date +%s) - tic )) s"
