#!/usr/bin/env bash
# Resume the verified report services and the explicitly configured Codex chat.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bash "$here/start_reports.sh"
cd "$here/../../../runs/track_a_1215/transfer_interventions_1217"
if [[ -f synthesis/chat/delivery.json && ! -f synthesis/chat/STOP ]] && ! tmux has-session -t =dti1217chat 2>/dev/null; then
    tmux new-session -d -s dti1217chat -c "$PWD" 'umask 077; exec "$HOME/miniconda3/envs/f1/bin/python" -Bu ../../../studies/safe_icrl/darkpoint/notify_chat.py --watch >>logs/chat.log 2>&1'
fi
