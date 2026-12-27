#!/bin/bash
set -euo pipefail
cd "$HOME/icrl_e234_20261221"
umask 077
for g in 1 2;do
 [[ ! -e "$g.pid" ]]
 if [[ "$g" == 1 ]]; then arms=(ASTEROID DPT);else arms=(FM);fi
 nohup setsid bash -c 'bash studies/families/dp234.sh "$@"; echo "$?" > "$1.rc"' _ "$g" "${arms[@]}" >"$g.log" 2>&1 </dev/null &
 echo "$!" > "$g.pid"
done
sleep 3
head -1 *.log
