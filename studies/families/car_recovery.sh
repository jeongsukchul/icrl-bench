#!/bin/bash
# A single conditional retry per active training worker. Always require a committed checkpoint.
source "$(dirname "$0")/env.sh"
gpu=$1; seed=$2; prev=$3
f="$res/logs/$prev"
until [[ -s "$f.rc" ]];do
  [[ ! -e "$res/STOP" ]] || exit 8
  sleep 30
done
if [[ $(cat "$f.rc") == 0 ]] ; then exit 0;fi
[[ $(cat "$f.rc") == 1 && -s "$res/models/E25-$seed/teacher/progress.json" ]] || exit 7
grep -q '^RuntimeError: Nonfinite Teacher PPO' "$f.log" || exit 7
[[ ! -s "$res/models/E25-$seed/teacher/fit.json" ]] || exit 7
printf '\n- 시드 %s에서 PPO 수치 오류가 발생해 유효한 마지막 체크포인트에서 한 번만 재개했다. 학습 설정은 고정했다. 기존 실패 기록은 %s.log에 있다.\n' "$seed" "$prev" >> "$res/checks/E25-note.md"
for stage in train eval; do
   if [[ "$stage" == train ]];then args=(resume_car.py);else args=(paired.py E25);fi
   for n in {1..30};do
       [[ ! -f "$res/STOP" && ! -f "$res/PAUSE" ]] || exit 8
       rc=0
       bash "$p/device.sh" "$gpu" "E25-$seed" "${args[@]}" || rc=$?
       if [[ $rc == 0 ]];then break;fi
       if [[ $rc != 8 || $n == 30 ]];then exit "$rc";fi
       sleep 60
   done
done
