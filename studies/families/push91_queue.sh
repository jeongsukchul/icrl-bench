#!/bin/bash
source "$(dirname "$0")/env.sh"
exec "$PY" -Bu "$p/push91_queue.py" >>"$res/logs/E91-queue.log" 2>&1
