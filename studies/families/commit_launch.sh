#!/bin/bash
source "$(dirname "$0")/env.sh"
g=$1
job=$2
shift 2
log=$res/logs/$job-$(date +%s)
nohup setsid bash -c 'bash "$1/commit_gpu.sh" "$2" "$3" "${@:5}"; echo $? > "$4.rc"' _ "$p" "$g" "$job" "$log" "$@" >"$log.log" 2>&1 </dev/null &
echo "$!" >"$log.pid"
echo "$g $job $log"
