#!/bin/bash
set -eu
cd "$HOME/e30_darkpoint_all_1218"
p=studies/families
b=runs/track_a_1215/families_1218
name="$b/logs/$3-$2"
if [[ "$3" == zfit && -s "$b/models/E30-$2/latent/models/gaussian/fit.json" ]];then exit 0;fi
if [ -s "$b/pieces/E30-$3-$2-OOD.npz" ];then exit 0;fi
f="$name-$(date +%s)"
nohup setsid bash -c 'f=$1;shift; bash studies/families/e30_a6_job.sh "$@"; rc=$?; echo "$rc" > "$f.rc"; date -Is;exit "$rc"' _ "$f" "$@" </dev/null >"$f.log" 2>&1 &
echo "$! $f"
