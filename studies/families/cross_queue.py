"""Use the existing V100 locks and limit E211 to two independent workers."""
import fcntl
import shutil
import subprocess
import time
from pathlib import Path

from cross_success import DONORS, E, METHODS, SEEDS, SPLITS, cell, guard, out
from parity_queue import busy, logs


def sweep():
    guard()
    pids = {p.stem.rsplit('-',1)[0]:p for p in sorted(logs.glob('E211-*-*.pid'))}
    todo, active, issues = [], [], []
    for s in SEEDS:
        ready = all(cell(s,d,d,sp).exists() for d in DONORS for sp in SPLITS)
        for u, m in enumerate(DONORS + METHODS, 1):
            phase = 'collect' if u <= len(DONORS) else 'replay'
            tag = f'E{E}-{100*u+s}'
            ds = [m] if phase == 'collect' else DONORS
            if all(cell(s,d,m,sp).exists() for d in ds for sp in SPLITS):
                continue
            state = busy(tag,pids)
            if state == 'running':
                active.append(tag)
            elif state != 'pending':
                issues.append(tag)
            elif phase == 'collect' or ready:
                todo.append((tag,phase,m))
    count = len(list((logs.parent/'raw').glob('E211-*.npz')))
    text = [time.strftime('%F %T %Z'),f'New files {count}/180 · 36 reused from E203',f'In progress {active}',f'Needs checking {issues}']
    (out(E)/'status.md').write_text('\n\n'.join(text)+'\n')
    if count == 180:
        return True
    if not todo or len(active)>=2 or shutil.disk_usage(logs).free < 4*2**30:
        return False
    devices = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,name','--format=csv,noheader,nounits'],text=True)
    slots = 2-len(active)
    for line in devices.splitlines():
        gpu, used, name = map(str.strip,line.split(','))
        if gpu not in '0124567' or 'V100' not in name or int(used)>=128:
            continue
        if subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader']).strip():
            continue
        tag,phase,m = todo.pop(0)
        subprocess.run(['bash',str(Path(__file__).with_name('commit_launch.sh')),gpu,tag,'cross_success.py',phase,m],check=True)
        slots -= 1
        if not slots or not todo:
            break
    return False


if __name__=='__main__':
    with (logs/'cross-queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not sweep():
            time.sleep(4)
