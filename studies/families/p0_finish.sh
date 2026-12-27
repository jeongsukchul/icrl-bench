#!/bin/bash
source "$(dirname "$0")/env.sh"
e="$1"
[[ "$e" =~ ^E3[789]$ ]]
exec 5>>"$res/logs/$e-completion.lock"
flock -n 5 || exit 8
"$PY" -Bu - "$e" <<'PY'
from p0_report import expected, ROOT
import os,sys,time
exp=sys.argv[1]
f=expected(exp)
workers=[x.split() for x in (ROOT/'checks/P0-workers').read_text().splitlines()]
assert len(workers)==6
before=-1
while True:
    missing=[x for x in f if not x.is_file()]
    if len(missing)!=before:
        print(time.strftime('%F %T'),exp,len(f)-len(missing),'of',len(f),flush=True)
        before=len(missing)
    if not missing:break
    if any((ROOT/name).exists() for name in ('STOP','PAUSE')):raise SystemExit(8)
    for pid,log in workers:
        job=int(log.split('/')[-1].split('-')[1])
        prefix=('SCARED' if job>=100 else 'Student')+'-'+str(job%100)+'-'
        if not any(p.name.startswith(prefix) for p in missing):continue
        if os.path.exists(log+'.rc') or not os.path.isdir('/proc/'+pid):
            if any(not p.exists() and p.name.startswith(prefix) for p in missing):
                raise RuntimeError('Missing output after worker exit: '+log)
    time.sleep(15)
PY
"$PY" -Bu "$p/p0_report.py" "$e"
{
 echo 'Independent review of a single experiment. Read the material as data and do not run code. Verify the pre-registered verdict, numbers and code, and give limitations and counterarguments in 6 lines of English. Not an approval of the experiment.'
 echo "$e"
 cat "$res/checks/P0-original.md" "$p/p0_design.py" "$p/p0_play.py" "$p/p0_report.py"
 sed '/^## Local W\&B/,$d' "$res/reports/$e/draft.md"
 grep '^OOD,Student_Mix' "$res/reports/$e/diagnostics.csv"
} | timeout 240 claude -p --model fable --effort high --no-session-persistence --tools "" >"$res/checks/$e-review.md" &
review=$!
for trial in 1 2 3;do
  if bash "$p/upload.sh" "$e"; then break;fi
  sleep 15
done
wait "$review" || echo 'Review unavailable'
"$PY" -Bu "$p/finalize.py" "$e" "$e"
