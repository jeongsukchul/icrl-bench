#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
d=studies/action_match
v=runs/track_a_1215/action_match
py=$HOME/miniconda3/envs/f1/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>>"$v/finish.lock"
flock -n 9
sha256sum -c "$v/checks/analysis.sha256"
"$py" -B "$d/check_weights.py"
"$py" -B "$d/test_analysis.py"
"$py" -B "$d/analysis.py"
"$py" -B "$d/verify.py"
"$py" -B "$d/action_log.py"
"$py" -B "$d/report.py"
if [[ ! -s "$v/checks/E22-review.md" ]];then
    bash "$d/review.sh" &
    review=$!
fi
"$py" -B "$d/figure.py" || echo 'chart unavailable'
bash "$d/upload.sh" E22 || echo 'W&B pending'
"$py" -B "$d/report.py"
"$py" -B "$d/notify_once.py"
if [[ -n ${review:-} ]];then
    wait "$review" || echo 'Fable review pending'
    "$py" -B "$d/report.py"
fi
