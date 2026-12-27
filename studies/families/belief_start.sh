#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
log=$PWD/runs/track_a_1215/families_1218/logs
g=$1
tmux new-session -d -s "belief-$g" "cd $PWD && bash studies/families/belief_queue.sh $* >>$log/belief-$g.log 2>&1"
