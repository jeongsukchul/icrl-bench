"""One worker per free V100 with the same project and device locks as E211."""
import fcntl
from pathlib import Path
import shutil
import subprocess
import time
import traceback

from cross_recheck import METHODS, NEW, ROOT, SPLITS, cell, label, prepare, seeds
from parity_queue import busy, logs

P=Path(__file__).parent
ORDER=[226,224,225,223,212,218,215,216,217,219,221,220,214,213,222]


def sweep():
    pids={p.stem.rsplit('-',1)[0]:p for p in sorted(logs.glob('E2??-*-*.pid'))}
    status=['# E211 follow-up · cross evaluation of success history',time.strftime('%F %T %Z'),
            '', '|Task|Files before verification|Running|Failure or wait reason|Next job|','|---|---|---|---|---|']
    todo=[]
    short={232,227,228,229,230,226,224,225,223,212,218,222,215,216,217}
    count=running=fast=0
    for rank,i in enumerate(ORDER):
        pending=[];active=[];issues=[]
        total=sum(1 for _ in (ROOT/'raw').glob(f'E{i}-*.npz'))
        count+=total
        try:
            ready=prepare(i)
            if not ready:issues.append('waiting for E194 source')
        except Exception as ex:
            traceback.print_exc()
            ready=False
            issues.append(str(ex) or 'check verification')
        for s in seeds(i):
            captured=all(cell(i,s,d,d,sp).is_file() for d in METHODS for sp in SPLITS)
            for u,m in enumerate(METHODS+METHODS,1):
                phase='collect' if u<=len(METHODS) else 'replay'
                donors=(m,) if phase=='collect' else METHODS
                if all(cell(i,s,d,m,sp).exists() for d in donors for sp in SPLITS):continue
                tag=f'E{i}-{100*u+s}'
                state=busy(tag,pids)
                if state=='running':active.append(tag)
                elif state!='pending':issues.append(tag)
                elif ready and (phase=='collect' or captured):
                    # Cover each environment first, then alternate tasks and finish each seed.
                    priority=(0 if not total else 1,s,u)
                    pending.append((priority,tag,phase,m))
        running+=len(active)
        if i in short:fast+=len(active)
        if pending and not issues:
            for ix,(priority,tag,phase,m) in enumerate(sorted(pending)):
                # Balance the new suite by completed files when only two slots rotate.
                order=(0,total,rank) if i in NEW else (1,total,rank)
                todo.append((len(active)+ix,priority[0],order,tag,i,phase,m))
        status.append(f'|E{i} {label(i)}|{total}/216|{", ".join(active)}|{", ".join(issues)}|{len(pending)}|')
    status+=['',f'Total {count}/{216*len(ORDER)} · running {running}']
    (ROOT/'reports/CROSS_STATUS.md').write_text('\n'.join(status)+'\n')
    from matched_jobs import jobs
    additions,used,left=jobs(pids)
    if (ROOT/'reports/E232/manifest.json').exists():
        from factorial232 import queued
        extra,active232,outstanding=queued(pids)
        additions+=extra
        used+=active232
        left+=outstanding
    running+=used
    fast+=used
    todo+=additions
    if count==216*len(ORDER) and not left:return True
    if not todo or running>=4 or shutil.disk_usage(ROOT).free<5*2**30:return
    todo.sort()
    gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,name','--format=csv,noheader,nounits'],text=True)
    for line in gpus.splitlines():
        gpu,used,name=map(str.strip,line.split(','))
        if gpu not in set('0124567') or 'V100' not in name or int(used)>=128:continue
        if subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader']).strip():continue
        # Reserve one slot for short jobs when the remaining jobs are long.
        index=0
        if not fast:
            index=next((j for j,item in enumerate(todo) if item[4] in short),0)
        elif running==fast:
            # Keep one slot rotating through the older long-running crossovers.
            index=next((j for j,item in enumerate(todo) if item[4] not in short),0)
        _,_,_,tag,i,phase,m=todo.pop(index)
        fast+=int(i in short)
        worker={'factorial':'factorial232.py','fit':'matched_run.py'}.get(phase,'suite_run.py')
        subprocess.run(['bash',str(P/'commit_launch.sh'),gpu,tag,worker,str(i),phase,m],check=True)
        running+=1
        if not todo or running>=4:break


if __name__=='__main__':
    with (logs/'suite-queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                if sweep():break
            except Exception:
                traceback.print_exc()
            time.sleep(6)
