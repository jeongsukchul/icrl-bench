#!/bin/bash
source "$(dirname "$0")/env.sh"
for step in {1..360}; do
    [[ $(find "$res/raw" -name 'E48-*.npz'|wc -l) == 6 ]] && break
    sleep 3
done
test "$(find "$res/raw" -name 'E48-*.npz'|wc -l)" = 6
export MPLCONFIGDIR="$res/tmp/mpl"
"$PY" -u "$p/e48_summary.py"
"$PY" -u "$p/e48_audit.py" >"$res/checks/E48-audit.log" 2>&1 &
audit=$!
"$PY" -u "$p/e48_plot.py" >"$res/checks/E48-plot.log" 2>&1 &
plot=$!
"$PY" -u "$p/e48_diagnostics.py" >"$res/checks/E48-diag.log" 2>&1
wait "$audit"
wait "$plot"
echo 'Audit complete'
