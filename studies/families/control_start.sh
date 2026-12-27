#!/bin/bash
source "$(dirname "$0")/env.sh"
cd "$p"
exec "$PY" -Bu "control_$1.py" >>"$res/logs/control-$1.log" 2>&1
