#!/bin/bash
source "$(dirname "$0")/env.sh"
for step in {1..360};do
  if [ "$(find "$res/raw" -name 'E47-*.npz'|wc -l)" = 18 ];then break;fi
  sleep 5
done
test "$(find "$res/raw" -name 'E47-*.npz'|wc -l)" = 18
"$PY" "$p/e47_summary.py"
"$PY" "$p/e47_audit.py"
"$PY" "$p/e47_replay.py" >"$res/checks/E47-torch.log" 2>&1
MPLCONFIGDIR="$res/tmp/mpl" "$PY" "$p/e47_diagnostics.py" >"$res/checks/E47-diag.log" 2>&1
