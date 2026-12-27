"""Use at most two otherwise idle V100s. Keep the existing queues running."""
from parity_queue import busy,logs,P
from lake_replay import *
import fcntl,subprocess
with (logs/'lake-dispatch.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        guard()
        pids={p.stem.rsplit('-',1)[0]:p for p in sorted(logs.glob('E210-*-*.pid'))}
        active=0
        todo=[]
        for s in SEEDS:
            tag=f'E210-{100+s}'
            if all(raw(I,s,m,sp).exists() for m in METHODS[2:] for sp in splits(190)):continue
            status=busy(tag,pids)
            if status=='running':active+=1
            elif status=='pending':todo.append(tag)
            else:note('inspect',tag,status)
        if not active and not todo:break
        if todo and active<2:
            rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,name','--format=csv,noheader,nounits'],text=True)
            for line in rows.splitlines():
                gpu,used,name=map(str.strip,line.split(','))
                if gpu not in '0124567' or 'V100' not in name or int(used)>=128:continue
                subprocess.run(['bash',str(P/'commit_launch.sh'),gpu,todo.pop(0),'lake_replay.py','210'],check=True)
                active+=1
                if not todo or active>=2:break
        time.sleep(4)
