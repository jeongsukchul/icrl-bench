#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1
id=$2
seed=$3
shift 3
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 6>>"$HOME/.icrl-$uuid.lock"
flock -n 6 || exit 8
for method in "$@";do
    bash "$p/device.sh" "$gpu" "$id-$seed" "${id,,}_eval.py" "$method"
done
