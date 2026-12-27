#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
r=runs/track_a_1215/latent_next
for job; do
    IFS=: read -r gpu exp seed tag <<<"$job"
    f="$r/logs/$exp-$seed-${tag:-main}-$(date +%s)"
    nohup setsid bash -c 'bash studies/latent_next/device.sh "$1" "$2" "$3" "$4"; rc=$?; echo "$rc" >"$5.rc"; exit "$rc"' _ "$gpu" "$exp" "$seed" "$tag" "$f" >"$f.log" 2>&1 </dev/null &
    echo "$! $gpu $exp $seed $tag $f"
done
