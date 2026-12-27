#!/bin/bash
source "$(dirname "$0")/env.sh"
uuid=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)
exec 6>>"$HOME/.icrl-$uuid.lock"
flock -n 6 || exit 8
bash "$p/device.sh" "$1" "E69-$2" replay69_shape.py
