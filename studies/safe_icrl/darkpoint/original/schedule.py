"""Schedule only the 3 shared references and six stage-1 checkpoint evaluations."""
from spec import *
import subprocess as sub, os, fcntl, sys
lock=open(ROOT/'logs/e04.guard','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
active={};failed=set()
def free():
    ids=sub.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=8)
    busy={v[0] for v in active.values()}
    for row in ids.strip().splitlines():
        gpu,mem,util=map(int,row.split(','))
        if gpu in (0,1,2,4,5,6,7) and gpu not in busy and mem<256 and util==0:
            yield str(gpu)
def task_ready(name,s):
    if name=='reference':return True
    d=ROOT/'bw/training'/f'{name.split("_")[1]}_s{s}'
    f=d/'complete.json'
    if not f.is_file():return False
    v=read(f)
    return v['completed'] and (d/v['checkpoint']).is_file()
for _ in range(2160):
    if (ROOT/'PAUSE').exists():break
    for key,(gpu,p,log) in list(active.items()):
        rc=p.poll()
        if rc is None:continue
        del active[key]
        log.close()
        if rc==32:continue
        note(key,gpu,'rc',rc)
        if rc:
            failed.add(key);continue
        with open(ROOT/f'logs/wb-{key}.log','a') as wb:
            sub.Popen([sys.executable,'-u','mirror.py',*key.rsplit('_',1)],stdout=wb,stderr=sub.STDOUT)
    waiting=[];remaining=0
    for name in ('reference','student_goal','student_raw'):
        for s in range(42,45):
            k=f'{name}_{s}'
            if k in active or k in failed or (OUT/k/'OOD.npz').exists():continue
            remaining+=1
            if task_ready(name,s):waiting.append((k,name,str(s)))
    if not remaining and not active:break
    if waiting:
        try:available=list(free())
        except Exception as e: note('inventory retry',str(e));time.sleep(30);continue
        for (k,name,s),gpu in zip(waiting,available):
            log=open(ROOT/f'logs/{k}.log','a')
            p=sub.Popen(['bash','device.sh',gpu,'student_eval.py',name,s],stdout=log,stderr=sub.STDOUT)
            active[k]=(int(gpu),p,log)
            note('started',k,gpu,p.pid)
    time.sleep(30)
note('end scheduler',failed)
