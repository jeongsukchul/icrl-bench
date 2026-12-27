#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
r=runs/track_a_1215/latent_value_1218
p=studies/latent_value
d=studies/safe_icrl/darkpoint
py=$HOME/miniconda3/envs/f1/bin/python
if ! tmux has-session -t =lv1218notify 2>/dev/null; then
    tmux new-session -d -s lv1218notify -c "$PWD" "umask 077; exec $py -Bu $d/notify_chat.py --root $r --watch >>$r/logs/chat.log 2>&1"
fi
if ! tmux has-session -t =lv1218e10 2>/dev/null && ! grep -q '"E10"' "$r/ready.json"; then
    tmux new-session -d -s lv1218e10 -c "$PWD" "umask 077; export PATH=$HOME/.local/bin:\$PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; exec $py -Bu $p/dispatch.py >>$r/logs/queue.log 2>&1"
fi
