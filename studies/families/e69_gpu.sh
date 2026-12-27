#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1
a=$2
seed=$3
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 6>>"$HOME/.icrl-$uuid.lock"
flock -n 6 || exit 8
case "$a" in fm) code=$seed;; gaussian) code=$((100+seed));; *) exit 2;; esac
bash "$p/device.sh" "$gpu" "E69-$code" e69_train.py "$a"
