#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
r=runs/track_a_1215/latent_value_1218
for job; do
    IFS=: read -r gpu exp s <<<"$job"
    f="$r/logs/$exp-$s-$(date +%s)"
    nohup setsid bash -c 'bash studies/latent_value/device.sh "$1" "$2" "$3"; rc=$?; echo "$rc" >"$4.rc"; exit "$rc"' _ "$gpu" "$exp" "$s" "$f" >"$f.log" 2>&1 </dev/null &
    echo "$! $gpu $exp $s $f"
done
