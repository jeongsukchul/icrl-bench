#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
o=runs/track_a_1215/switch_value_1217
for triplet in "$@"; do
    IFS=: read -r gpu exp seed <<< "$triplet"
    log="$o/logs/$exp-$seed"
    test ! -f "$log.log" || { echo "prior log $log" >&2; exit 1; }
    nohup setsid bash -c 'bash studies/switch_value/device.sh "$1" "$2" "$3"; r=$?; echo "$r" > "$4.exit"; exit "$r"' _ "$gpu" "$exp" "$seed" "$log" > "$log.log" 2>&1 </dev/null &
    echo "$! gpu$gpu $exp $seed"
done
