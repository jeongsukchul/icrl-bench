#!/bin/bash
source "$(dirname "$0")/env.sh"
export JAX_ENABLE_COMPILATION_CACHE=false
cd "$p"
exec "$PY" -Bu "feedback_$1.py" >>"$res/logs/feedback-$1.log" 2>&1
