#!/bin/bash
# Install under the current user only, from the previously bound study chat.
source "$(dirname "$0")/env.sh"
"$PY" -c 'from main_review_watch import bound;bound()'
"$PY" "$p"/test_research_supervisor.py
dest=$HOME/.config/systemd/user
mkdir -p "$dest"
printf 'ICRL_ROOT=%s\nCODEX_THREAD_ID=%s\nPATH=%s/.local/bin:/usr/local/bin:/usr/bin:/bin\n' "$repo" "$CODEX_THREAD_ID" "$HOME" > "$HOME/.config/icrl-research.env"
chmod 600 "$HOME/.config/icrl-research.env"
install -m 600 "$p"/icrl-research@.service "$p"/icrl-watch.{service,timer} "$dest/"
systemctl --user daemon-reload
systemctl --user enable --now icrl-watch.timer
systemctl --user start icrl-watch.service
