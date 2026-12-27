#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1
seed=$2
[[ "$seed" =~ ^4[234]$ && "$gpu" =~ ^[0124567]$ ]]
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 5>>"$res/logs/E67-$seed.worker.lock"
exec 6>>"$HOME/.icrl-$uuid.lock"
flock -n 5 && flock -n 6 || exit 8
for k in FM Gaussian; do
  if [[ -s "$res/raw/E67-$seed-${k}Random-OOD.npz" ]]; then continue; fi
  bash "$p/device.sh" "$gpu" "E67-$seed" actor_transfer.py E67 "$k"
done
echo "complete E67 $seed"
