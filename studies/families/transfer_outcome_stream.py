"""Publish completed per-seed training logs and validated split pairs before final aggregation."""
import time, sys
from transfer_outcome_spec import *
from transfer_outcome_report import training,measure
from e40_stream import main

def follow(i):
    done=set()
    anchors={}
    for _ in range(1440):
        check(i)
        if (out(i)/'check.json').exists():return
        batch=[]
        for job in training(i):
            if job[0]['id'] not in done:batch.append(job)
        for s in SEEDS:
            for m in methods(i):
                if (s,m) in done or not all(result(i,s,m,sp).exists() for sp in SPLITS):continue
                job,_=measure(i,s,m,anchors)
                batch.append(job)
                done.add((s,m))
        if batch:
            main(lambda:batch)
            done.update(j[0]['id'] for j in batch)
        time.sleep(15)
if __name__=='__main__':follow(int(sys.argv[1]))
