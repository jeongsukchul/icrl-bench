#!/bin/bash
source "$(dirname "$0")/env.sh"
export ICRL_P0_REPLICATION=1
id=$1
[[ $id =~ ^(148|149|150)$ ]]
d="$res/reports/E$id"
exec 5>>"$res/logs/E$id-completion.lock"
flock -n 5 || exit 8
"$PY" -Bu - "$id" <<'PY'
import sys,time
from p0_spec import *
i=int(sys.argv[1])-3
paths=[file(i,s,m,sp) for s in SEEDS for m in METHODS[i] for sp in (('Train',*SPLITS) if i==145 else SPLITS)]
for _ in range(180):
    guard(i)
    pending=[p for p in paths if not p.exists()]
    if not pending:break
    print(len(pending),'pending',pending[0].name)
    time.sleep(8)
else:raise RuntimeError('Incomplete')
PY
"$PY" -Bu "$p/p0_report.py" "$((id-3))"
pids=()
for part in 0 1 2 3; do
    timeout 420 "$PY" -Bu -c "from residual_report import records;from e40_stream import main;main(lambda:records($id)[$part::4])" > "$res/logs/E$id-stream-$part.log" 2>&1 &
    pids+=($!)
done
{
    echo 'Independently check decision and principal limitation in English, 100 words. New training seeds 45-50 on identical eval maps, 42-44 original descriptive only. No tools. Source excerpts below.'
    head -10 "$d/draft.md"
    if [[ $id == 148 ]]; then
        sed -n '33,69p' "$p/p0_probe.py"
        grep -E '^\|(ID|OOD|Train)\|(FM|FullFM|EmptyFM|goal y|corridor)\|' "$d/draft.md"
    else
        sed -n '17,74p' "$p/p0_route.py"
        grep -E '^\|(ID|OOD)\|(Mean Both − |UpdatedSample − UpdatedPoint|Both − Random|Both − Original)' "$d/draft.md"
    fi
} | timeout 125 claude -p --model fable --effort high --tools "" >"$res/checks/E$id-review.md" 2>"$res/checks/E$id-review.err" || echo 'Fable unavailable'
for pid in "${pids[@]}"; do wait "$pid"; done
echo 'checks done'
