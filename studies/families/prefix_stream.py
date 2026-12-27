import traceback,time,fcntl
from prefix_report import *
from e40_stream import main
lock=(ROOT/'logs/prefix-stream.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
while True:
    seen=0
    for e in TASKS:
        try:
            todo=list(jobs(e,True))
            if todo:
                seen+=len(todo)
                main(lambda:iter(todo))
        except Exception:
            seen+=1
            traceback.print_exc()
    if not seen and all((ROOT/f'reports/E{e}.md').exists() for e in TASKS):break
    time.sleep(30)
