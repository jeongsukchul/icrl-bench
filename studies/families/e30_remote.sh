#!/bin/bash
source "$(dirname "$0")/env.sh"
target="sukchul@SERVER_ADDRESS"
conn="ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=12 -o ServerAliveCountMax=2 -S /tmp/crax20m-ssh.DBtewcUn/connection -p 7777"
a="$target:e30_darkpoint_all_1218"
b="runs/track_a_1215/families_1218"
remote(){ $conn "$target" "cd ~/e30_darkpoint_all_1218 && $*"; }
copy(){ rsync -aR --timeout=50 -e "$conn" "$@" "$a/"; }
case "$1" in
code) copy --exclude=__pycache__ src/icrl_bench tools/run_crax_multitask_posterior.py studies/families/{common.py,e30_train.py,paired.py,e30_a6_job.sh,e30_a6_start.sh} runs/track_a_1215/transfer_interventions_1217/estimator/inputs/{fit,split}.json runs/darkpoint_order_1216/raw_s{42,43,44}/teacher/{fit.json,policy.msgpack};;
play) copy studies/families/e30_play.py;;
xy) copy "$b/models/E30-$2/labels.json" "$b/models/E30-$2"/models/{fm,gaussian}/{fit.json,model.msgpack};;
teacher) copy "$b/models/E30-$2"/teacher/{fit.json,policy.msgpack};;
start) remote "bash studies/families/e30_a6_start.sh $2 $3 $4";;
sync) rsync -a --timeout=40 -e "$conn" --include='*/' --include='*.json' --include='metrics.jsonl' --include='model.msgpack' --exclude='*' "$a/$b/models/" "$res/models/"
mkdir -p "$res/a6000full" "$res/pieces"
rsync -a --timeout=40 -e "$conn" --include='E30-*.npz' --exclude='*' "$a/$b/pieces/" "$res/pieces/"
rsync -a --timeout=40 -e "$conn" --include='*.log' --include='*.rc' --exclude='*' "$a/$b/logs/" "$res/a6000full/";;
esac
