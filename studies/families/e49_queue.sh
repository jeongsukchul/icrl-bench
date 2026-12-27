#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1
shift
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 6>>"$HOME/.icrl-$uuid.lock"
flock -n 6 || exit 8
for task in "$@"; do
  IFS=: read -r stage method seed <<<"$task"
  case $method in fm) offset=0;; gaussian) offset=100;; rma) offset=200;; *) exit 2;; esac
  [[ $stage == train || $stage == eval ]]
  bash "$p/device.sh" "$gpu" "E49-$((offset+seed))" "e49_$stage.py" "$method"
done
