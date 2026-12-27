"""Run registered jobs in idle V100 slots. No preemption and no blind retries."""
import fcntl,subprocess,sys
from commit_specs import *
p=REPO/'studies/families'
def jobs():
    for i,m in enumerate(('ASTEROID','DPT')):
        for s in SEEDS:
            yield 76,s,m,300+100*i+s,'commit_direct.py',m
    for s in SEEDS[1:]:
        yield 76,s,'Point',200+s,'commit_dark.py','rma'
    for s in SEEDS:
        yield 79,s,'ASTEROID',s,'commit_xland.py','all'
def main():
    with (ROOT/'logs/commit-queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            todo=[]
            for e,s,m,code,script,arg in jobs():
                check(e)
                tag=f'E{e}-{code}'
                if all(raw(e,s,m,sp).exists() for sp in SPLITS):continue
                logs=sorted((ROOT/'logs').glob(tag+'-*.log'))
                if logs:
                    if logs[-1].with_suffix('.rc').exists():note('inspect',tag)
                    continue
                if (p/script).exists() and (ROOT/f'checks/E{e}-launch').exists():todo.append((tag,script,arg))
            inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used','--format=csv,noheader,nounits'],text=True)
            for line in inventory.splitlines():
                if not todo:break
                g,name,mem=map(str.strip,line.split(','))
                if g=='3' or 'V100' not in name or int(mem)>100:continue
                uuid=subprocess.check_output(['nvidia-smi','-i',g,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
                with (REPO/'runs/darkpoint_strict/logs'/f'{uuid}.lock').open('a') as f:
                    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                subprocess.run(['bash',str(p/'commit_launch.sh'),g,*todo.pop(0)],check=True)
            if all(all(raw(e,s,m,sp).exists() for m in methods(e) for s in SEEDS for sp in SPLITS) for e in (76,79)):break
            time.sleep(30)
if __name__=='__main__':main()
