#!/usr/bin/env bash
# Start only the report services. Training and evaluation processes are separate.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
study=$here/../../../runs/track_a_1215/transfer_interventions_1217
cd "$study"
if [[ -e synthesis/STOP || -e synthesis/wandb/STOP ]]; then
    echo "Report service has a stop marker" >&2
    exit 1
fi
if ! tmux has-session -t =dti1217review 2>/dev/null; then
    tmux new-session -d -s dti1217review -c "$PWD" 'source env.sh; cd ../../../studies/safe_icrl/darkpoint; "$PY" -u review.py --watch --publish-local >>"$TMPDIR/../logs/synthesis.log" 2>&1'
fi
if ! tmux has-session -t =dti1217trainlog 2>/dev/null; then
    tmux new-session -d -s dti1217trainlog -c "$PWD" 'source env.sh; cd ../../../studies/safe_icrl/darkpoint; for a in goal raw;do for s in 42 43 44;do "$PY" -u student_log.py "$a" "$s" >>"$TMPDIR/../logs/live-$a$s.log" 2>&1 & done; done;wait'
fi
