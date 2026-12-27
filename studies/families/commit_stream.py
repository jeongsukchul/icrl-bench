"""Publish only complete, paired evaluations to the local W&B service."""
import time
from commit_report import jobs,verify
from commit_specs import *
from e40_stream import main
from results import rid

def stream(e):
    todo={(m,s) for m in methods(e) for s in SEEDS}
    while todo:
        check(e)
        batch=set()
        for m,s in sorted(todo):
            if not all(raw(e,s,m,sp).exists() for sp in SPLITS):continue
            if not all(raw(e,42,'FMBase',sp).exists() for sp in SPLITS):continue
            if m.endswith('Hold') and 'Relation' in m and e in (77,78):continue
            for sp in SPLITS:verify(e,s,m,sp)
            batch.add((m,s))
        if batch:
            main(lambda:jobs(e,batch))
            todo-=batch
        if todo:time.sleep(60)
if __name__=='__main__':
    import sys
    stream(int(sys.argv[1]))
