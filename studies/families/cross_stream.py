"""Upload only verified crossed evaluations to local W&B."""
import fcntl
from cross_report import (CASES, ROOT, SPLITS, read, cell, record, pending, publish, time, traceback)

def stream():
    todo = set(CASES)
    while todo:
        batch=[]
        for d,m,s in sorted(todo):
            if not all(cell(s,d,m,sp).exists() for sp in SPLITS):
                continue
            entry = record(d,m,s,{sp:read(d,m,s,sp) for sp in SPLITS})
            if pending(entry):
                batch.append(entry)
            else:
                todo.remove((d,m,s))
        if batch:
            try:
                publish(batch)
            except Exception:
                traceback.print_exc()
                time.sleep(30)
        elif todo:
            time.sleep(10)

if __name__=='__main__':
    with (ROOT/'logs/cross-stream.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stream()
