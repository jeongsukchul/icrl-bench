#!/bin/bash
source "$(dirname "$0")/env.sh"
target="sukchul@SERVER_ADDRESS"
conn="ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=12 -o ServerAliveCountMax=2 -S /tmp/crax20m-ssh.DBtewcUn/connection -p 7777"
a="$target:e29_darkpoint_xy_1218"
b="runs/track_a_1215/families_1218"
remote(){ $conn "$target" "cd ~/e29_darkpoint_xy_1218 && $*"; }
copy(){ rsync -aR --timeout=50 -e "$conn" "$@" "$a/"; }
case "$1" in
code) copy --exclude=__pycache__ src/icrl_bench studies/families/{common.py,e29_play.py,paired.py,e29_a6_job.sh,e29_a6_start.sh};;
xy) copy "$b/models/E29-$2/raw_labels.json" "$b/models/E29-$2"/models/{fm,gaussian}/{fit.json,model.msgpack};;
teacher) copy "$b/models/E29-$2"/teacher/{fit.json,policy.msgpack};;
start) remote "bash studies/families/e29_a6_start.sh $2 $3 $4";;
sync) mkdir -p "$res/a6000" "$res/pieces"
rsync -a --timeout=40 -e "$conn" --include='*.npz' --exclude='*' "$a/$b/pieces/" "$res/pieces/"
rsync -a --timeout=40 -e "$conn" --include='*.log' --include='*.rc' --exclude='*' "$a/$b/logs/" "$res/a6000/";;
esac
