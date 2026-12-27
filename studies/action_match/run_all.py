"""Dispatch each registered shard once. One process per free V100 with device locks."""
import fcntl
import os
import subprocess as sub
import time
from settings import *

def available():
    lines=sub.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu',
                            '--format=csv,noheader,nounits'],text=True)
    for line in lines.splitlines():
        gpu,name,mem,u=map(str.strip,line.split(','))
        if gpu in ('0','1','2','4','5','6','7') and 'V100' in name and int(mem)<128 and int(u)==0:
            yield gpu

def dispatch():
    integrity()
    assert read(ROOT/'checks/replay.json')['inputs']==sha(ROOT/'checks/inputs.json')
    jobs=[(s,sp,t) for pair in zip(STREAM['OOD'],STREAM['ID']) for s in SEEDS
            for sp,t in zip(('OOD','ID'),pair)]
    active={}
    failed={}
    cooldown={}
    while True:
        for gpu,(job,proc,path) in list(active.items()):
            rc=proc.poll()
            if rc is None: continue
            path.with_suffix('.rc').write_text(str(rc)+'\n')
            del active[gpu]
            print(time.strftime('%T'),'exit',job,gpu,rc)
            if rc==8: cooldown[gpu]=time.time()+20
            elif rc!=0 or not output(*job).is_file():
                failed[str(job)]=path.name
        pending=[j for j in jobs if not output(*j).is_file() and j not in [z[0] for z in active.values()]]
        if not failed and pending and not any((ROOT/f).exists() for f in ('STOP','PAUSE')):
            for gpu in available():
                if gpu in active or cooldown.get(gpu,0)>time.time(): continue
                if not pending:break
                job=pending.pop(0)
                seed,sp,st=job
                path=ROOT/'logs'/f'E22-{seed}-{st}-{int(time.time())}.log'
                with path.open('w') as log:
                    proc=sub.Popen(['bash',str(HERE/'device.sh'),gpu,str(seed),str(st)],
                            stdout=log,stderr=sub.STDOUT,stdin=sub.DEVNULL)
                print(time.strftime('%T'),'start',job,gpu,proc.pid)
                active[gpu]=(job,proc,path)
        store(ROOT/'status.json',dict(active={g:v[0] for g,v in active.items()},
              done=sum(output(*j).is_file() for j in jobs),pending=len(pending),failures=failed))
        if not active:
            if failed: raise RuntimeError(failed)
            if not pending or (ROOT/'STOP').exists(): return
        time.sleep(4)
if __name__=='__main__':
    os.umask(0o077)
    with (ROOT/'runner.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dispatch()
