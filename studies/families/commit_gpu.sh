#!/bin/bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
gpu=$1
shift
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 6>>"$HOME/.icrl-$uuid.lock"
flock -n 6 || exit 8
bash "$p/device.sh" "$gpu" "$@"
