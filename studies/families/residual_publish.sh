#!/bin/bash
source "$(dirname "$0")/env.sh"
i=$1
[[ $i =~ ^12[789]$ ]]
for part in 0 1 2 3; do
 "$PY" -Bu -c "from residual_report import records;from e40_stream import main;main(lambda:records($i)[$part::4])" > "$res/logs/E$i-stream-$part.log" 2>&1 &
done
wait
