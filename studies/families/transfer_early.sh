#!/bin/bash
# A single registered job can start once the pilot has reproduced the E49 ID trajectory.
source "$(dirname "$0")/env.sh"
gpu=$1
seed=$2
[[ $seed = 43 || $seed = 44 ]]
[[ -s "$res/raw/E66-42-FMFrozen-ID.npz" && ! -e "$res/raw/E66-$seed-FMRandom-OOD.npz" ]]
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 5>>"$res/logs/E66-$seed.worker.lock"
exec 6>>"$HOME/.icrl-$uuid.lock"
flock -n 5 && flock -n 6 || exit 8
[[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]]
exec bash "$p/device.sh" "$gpu" "E66-$seed" actor_transfer.py E66 FM
