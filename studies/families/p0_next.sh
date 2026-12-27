#!/bin/bash
source "$(dirname "$0")/env.sh"
until [[ -f "$res/raw/E148-50-MatchFM-OOD.npz" ]]; do
    for gpu in 1 2 4 5 6 7; do
        if [[ $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) -lt 128 ]]; then
            if bash "$p/p0_repeat_queue.sh" "$gpu" 148:50; then exit 0; else rc=$?; fi
            if [[ $rc != 8 ]]; then exit "$rc"; fi
        fi
    done
    sleep 12
done
