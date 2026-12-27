#!/bin/bash
# Requires verified public assets and checkpoint under $res/door. Never edits upstream.
source "$(dirname "$0")/env.sh"
cd "$res/door"
[[ $(git -C SCOUT rev-parse HEAD) == cdb079ccf9f40c5ed120261f665945aeff3a6473 ]]
printf '%s\n' '54739954688ff7ae4746d85fd0cb96d6  door.pt' 'db220793e9c1a34e8cad3f84cf2d4326  door_assets.zip' | md5sum -c -
tmp=$(mktemp "$TMPDIR/door235.XXXXXX")
trap 'rm -f "$tmp"' EXIT
sed '/^def run_door_rollouts/,$d' SCOUT/scout/envs/door/rollout.py >"$tmp"
patch --batch "$tmp" <"$p/door235.patch"
if [[ -f door_physics235.py ]]; then cmp door_physics235.py "$tmp"; else cp "$tmp" door_physics235.py; fi
