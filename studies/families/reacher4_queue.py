"""Use the established per-device locks, with one E119 process per free local V100."""
from reacher4 import *
import fcntl, time, os, shutil
from pathlib import Path
L=ROOT/'logs'
P=Path(__file__).parent
def tick():
    check()
    pending=[]
    active=finished=0
    for b in JOBS:
        for seed in SEEDS:
            name=f'E119-{(JOBS.index(b)+1)*100+seed}'
            if all(raw(E,seed,m,sp).exists() for m in outputs(b) for sp in SPLITS):
                finished+=1
                continue
            if b.startswith('Use') and not all((modeldir(E,seed)/(m+'.json')).exists() for m in (*TRAIN,'Fit'+b[3:]+'Full')):continue
            logs=sorted(L.glob(name+'-*.pid'))
            if logs:
                p=logs[-1]
                rc=p.with_suffix('.rc')
                if not rc.exists():
                    if Path('/proc',p.read_text().strip()).exists() or time.time()-p.stat().st_mtime<30:
                        active+=1
                        continue
                    raise RuntimeError('Interrupted '+str(p))
                if rc.read_text().strip()!='8':raise RuntimeError('Failed '+str(p))
            pending.append((name,b))
    note(finished,'finished',active,'running',len(pending),'pending')
    if finished==30:return True
    if not pending or shutil.disk_usage(ROOT).free<8*1024**3:return
    for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used','--format=csv,noheader,nounits'],text=True).splitlines():
        gpu,device,mem=line.split(', ')
        if gpu in '456' and not all(raw(120,int(gpu)+38,'Memory'+k,sp).exists() for k in ('FM','Gaussian') for sp in SPLITS):continue
        if not pending:break
        if gpu not in '0124567' or 'V100' not in device or int(mem)>127:continue
        tag,b=pending.pop(0)
        subprocess.run(['bash',str(P/'commit_launch.sh'),gpu,tag,'reacher4.py',b],check=True)
        time.sleep(.4)

if __name__=='__main__':
    lock=(L/'E119-queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert (D/'preflight.json').exists()
    while not tick():time.sleep(10)
