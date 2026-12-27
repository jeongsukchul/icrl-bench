#!/bin/bash
# 2026-12-27: teacher-reuse variants (orig_latent2.py) in the original ASTEROID protocol, seeds 42-44.
# usage: queue_orig5.sh "<gpu>=<arm>:<config>[,<arm>:<config>...]" ...
# Each GPU takes its groups in order. A group starts when the GPU has no compute process and the teacher
# checkpoints exist, and runs its three seeds side by side on that GPU. GPU 3 of the benchmark server is never listed.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
for spec in "$@"; do
  g=${spec%%=*}
  nohup setsid bash -c 'here=$1; g=$2; IFS=, read -ra groups <<< "$3"
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader) WANDB_MODE=disabled MPLBACKEND=Agg
    export PYTHONPATH=$work/orig/asteroid:$here TMPDIR=$work/tmp OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
    cd "$work/orig/asteroid"
    for grp in "${groups[@]}"; do arm=${grp%%:*}; cfg=${grp##*:}
      until [ -f results/truez/truez-$cfg-seed42/final_model.pth ] && [ -f results/truez/truez-$cfg-seed43/final_model.pth ] && [ -f results/truez/truez-$cfg-seed44/final_model.pth ] \
            && [ -z "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 90; done
      sleep $((RANDOM % 20)); [ -z "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)" ] || { sleep 120; until [ -z "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 90; done; }
      echo "group $arm $cfg starts on $g at $(date +%H:%M)"
      for s in 42 43 44; do
        [ -f results/$arm/$arm-$cfg-seed$s/final_model.pth ] && continue
        ( tic=$(date +%s); "$work/orig/venv/bin/python" -u "$work/orig_latent2.py" --config configs/$cfg.yaml --seed $s --arm $arm > "$work/out/logs/orig5_${arm}_${cfg}_$s.log" 2>&1 || echo "FAILED $arm $cfg $s"
          echo "done $arm $cfg $s in $(( $(date +%s) - tic )) s" ) &
      done; wait
    done; echo "worker $g done"' _ "$here" "$g" "${spec#*=}" > "$work/out/logs/orig5_gpu$g.log" 2>&1 < /dev/null &
done
echo queued
