#!/bin/bash
set -euo pipefail
cd "$HOME/icrl_e233_20261221"
umask 077
for pair in 1:ASTEROID 2:FM;do
 g=${pair%:*}; m=${pair#*:}
 mkdir -p prior-default
 for f in "$m.log" "$m.rc" "$m.pid"; do if [[ -e "$f" ]];then mv -n "$f" prior-default/; fi; done
 nohup setsid bash -c 'bash studies/families/handoff_fp32.sh "$1" "$2"; echo "$?" > "$2.rc"' _ "$g" "$m" >"$m.log" 2>&1 </dev/null &
 echo "$!" > "$m.pid"
done
sleep 3
head -1 *.log
