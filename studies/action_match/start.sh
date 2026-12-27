#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
r=runs/track_a_1215/action_match
for job; do
    IFS=: read -r gpu exp seed tag <<<"$job"
    f="$r/logs/$exp-$seed-${tag:-main}-$(date +%s)"
    nohup setsid bash -c 'bash studies/action_match/device.sh "$1" "$2" "$3"; rc=$?; echo "$rc" >"$4.rc"; exit "$rc"' _ "$gpu" "$seed" "$tag" "$f" >"$f.log" 2>&1 </dev/null &
    echo "$! $gpu $exp $seed $tag $f"
done
