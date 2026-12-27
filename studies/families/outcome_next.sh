#!/bin/bash
source "$(dirname "$0")/env.sh"
for ((t=0;t<500;t++)); do
  if [[ $(find "$res/models/E131" -name 'attempts.sha' |wc -l) == 3 ]]; then break; fi
  sleep 5
done
[[ $(find "$res/models/E131" -name 'attempts.sha' |wc -l) == 3 ]]
sleep 6
"$PY" tools/check_research_queue.py
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv
SPECS="0:131:42 1:131:43 2:131:44" bash "$p/outcome_launch.sh" run
