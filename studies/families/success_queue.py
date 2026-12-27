"""Independent, bounded lane on the existing per-device ownership locks."""
import fcntl
import subprocess
import time
import traceback
import shutil
from pathlib import Path
from parity_queue import busy,logs
from success_spec import *
P=Path(__file__).parent
def sweep():
    pids={p.stem.rsplit('-',1)[0]:p for p in sorted(logs.glob('E2??-*-*.pid'))}
    lines=['# P0 · P1 · P2',time.strftime('%F %T %Z'),'','|ID|Complete jobs|Running|Errors or missing|Ready|','|---|---|---|---|---|']
    todo=[]
    total=0
    for i in BASE:
        guard(i)
        active=[];failed=[];pending=[];done=0
        for s in seeds(i):
            for u,m in enumerate(jobs(i),1):
                tag=f'E{i}-{100*u+s}'
                if all(raw(i,s,a,sp).exists() for a in products(m) for sp in SPLITS):
                    done+=1
                    continue
                state=busy(tag,pids)
                if state=='running':active.append(f'{m}-{s}')
                elif state!='pending':failed.append(f'{m}-{s}')
                elif (out(i)/'tested').exists():
                    if i in VALID and m not in METHODS[:2] and not (modeldir(i,s)/'ASTEROID.json').exists():continue
                    pending.append((tag,i,m))
        total+=len(active)
        lines.append(f'|E{i} {label(i)}|{done}/{len(jobs(i))*len(seeds(i))}|{", ".join(active)}|{", ".join(failed)}|{len(pending)}|')
        # Collect the P2 shared buffers early and interleave studies without changing job IDs.
        pending.sort(key=lambda job: (job[2] not in ('ASTEROID','Memory'), int(job[0].split('-')[1])%100))
        last=max((path.stat().st_mtime for tag,path in pids.items() if tag.startswith(f'E{i}-')
                  and not (path.with_suffix('.rc').exists() and path.with_suffix('.rc').read_text().strip()=='8')),default=0)
        todo.extend((len(active)+u,last,*job) for u,job in enumerate(pending))
    (ROOT/'reports/SUCCESS_STATUS.md').write_text('\n'.join(lines)+'\n')
    if not todo or shutil.disk_usage(ROOT).free<4*2**30:return
    # Use at most two concurrent slots while the existing parity study needs GPUs.
    slots=(2 if any(not (ROOT/f'reports/E{e}.md').exists() for e in range(188,195)) else 7)-total
    devs=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,name','--format=csv,noheader,nounits'],text=True)
    todo.sort(key=lambda x:(x[0],x[1],x[3]%2==0,-x[3]))
    for line in devs.splitlines()[::-1]:
        if not todo or slots<=0:return
        gpu,used,name=map(str.strip,line.split(','))
        if gpu not in set('0124567') or 'V100' not in name or int(used)>=128:continue
        _,_,tag,i,m=todo.pop(0)
        script='success_fork.py' if i in FORK else 'success_train.py'
        subprocess.run(['bash',str(P/'commit_launch.sh'),gpu,tag,script,str(i),m],check=True)
        slots-=1
if __name__=='__main__':
    lock=open(logs/'success-queue.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not all((ROOT/f'reports/E{i}.md').exists() for i in BASE):
        try:sweep()
        except Exception:traceback.print_exc()
        time.sleep(8)
