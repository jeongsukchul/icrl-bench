#!/bin/bash
source "$(dirname "$0")/env.sh"
e=$1
exec 7>>"$res/checks/E$e-finish.lock"
flock -n 7 || exit 8
out=$res/reports/E$e
"$PY" -u - "$e" <<'PY'
from commit_specs import *
import sys
e=int(sys.argv[1])
paths=[raw(e,s,m,sp) for m in methods(e) for s in SEEDS for sp in SPLITS]
last=None
while True:
    check(e)
    count=sum(p.exists() for p in paths)
    if count!=last:note(e,count,len(paths))
    if count==len(paths):break
    last=count
    time.sleep(15)
PY
"$PY" -Bu "$p/commit_report.py" "$e"
timeout 1800 "$PY" -Bu "$p/commit_report.py" "$e" publish >"$res/logs/E$e-wandb.log" 2>&1 &
stream=$!
{
 echo 'Independent experiment reviewer, English, under 160 words, no tools. Verify main interpretation. Flag confounds, missing controls, threats to validity and differences from original ASTEROID.'
 cat "$out/registered.md" "$repo/research/protocols/20261220_commitment_checks.md"
 sed '/Local W&B:/,$d' "$out/draft.md"
 cat "$p/commit_report.py"
 case "$e" in
  76) cat "$p/commit_dark.py" "$p/commit_direct.py";;
  79) cat "$p/commit_xland.py" "$p/commit_direct.py";;
  *) cat "$p/commit_transfer.py" "$p/commit_reach.c";;
 esac
} | timeout 150 claude -p --model fable --effort high --no-session-persistence --tools "" >"$res/checks/E$e-review.md" 2>"$res/checks/E$e-review.err" || echo 'Fable unavailable'
for i in {1..8};do kill -0 "$stream" 2>/dev/null || break; sleep 3; done
"$PY" -Bu "$p/finalize.py" E"$e" E"$e"
wait "$stream" || echo 'W&B incomplete'
