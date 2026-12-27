#!/bin/bash
set -eu
cd "$HOME/e29_darkpoint_xy_1218"
p=studies/families
b=runs/track_a_1215/families_1218
name="$b/logs/$3-$2"
if [ -s "$b/pieces/E29-$3-$2-OOD.npz" ];then exit 0;fi
f="$name-$(date +%s)"
nohup setsid bash -c 'f=$1;shift; bash studies/families/e29_a6_job.sh "$@"; rc=$?; echo "$rc" > "$f.rc"; date -Is;exit "$rc"' _ "$f" "$@" </dev/null >"$f.log" 2>&1 &
echo "$! $f"
