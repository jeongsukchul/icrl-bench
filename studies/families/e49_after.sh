#!/bin/bash
source "$(dirname "$0")/env.sh"
prior=$1
shift
for i in {1..1800}; do
 if [[ -s "$prior" ]];then
    test "$(cat "$prior")" = 0
    exec bash "$p/e49_queue.sh" "$@"
 fi
 sleep 5
done
exit 1
