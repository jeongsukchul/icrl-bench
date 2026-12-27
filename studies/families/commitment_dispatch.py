"""One frozen policy per free V100, with the same lock hierarchy as belief_queue.sh."""
import fcntl
from pathlib import Path
import subprocess
import time
from common import ROOT, REPO, note, write
from commitment import SOURCE, SEEDS, done, ready
from belief_dispatch import available, paused

LOG = ROOT/'logs'
SLOTS = (2,4,5,1,0,6,7)
ORDER = [(e,s,k) for s in SEEDS for k in ('FM','Gaussian') for e in SOURCE]


def main():
    running,failed = {},{}
    while not paused():
        for gpu,(job,worker) in list(running.items()):
            code=worker.poll()
            if code is None:
                continue
            del running[gpu]
            note('exit',gpu,job,code)
            if code not in (0,8) or (code==0 and not done(*job)):
                failed[job]=code
        pending=[j for j in ORDER if j not in failed and not done(*j)
                 and all(j!=job for job,_ in running.values())]
        for gpu in SLOTS:
            jobs=[job for job in pending if ready(*job) and all(job[:2]!=r[:2] for r,_ in running.values())]
            if not jobs:
                break
            if gpu in running or not available(gpu):
                continue
            e,s,k=job=jobs[0]
            uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid',
                                          '--format=csv,noheader'],text=True).strip()
            log=LOG/f'commit-{e}-{s}-{k}.log'
            with log.open('a') as out:
                cmd=['flock','-n','-E','8',str(LOG/f'{e}-{s}.worker.lock'),
                     'flock','-n','-E','8',str(Path.home()/f'.icrl-{uuid}.lock'),
                     'bash','studies/families/device.sh',str(gpu),f'{e}-{s}','commitment.py',e,k]
                proc=subprocess.Popen(cmd,cwd=REPO,stdout=out,stderr=subprocess.STDOUT)
            running[gpu]=(job,proc)
            pending.remove(job)
            note('assigned',gpu,job)
            # Keep the two estimators for one seed serial under device.sh's per-seed lock.
            pending=[j for j in pending if j[:2]!=job[:2]]
        waiting=[j for j in ORDER if not done(*j) and j not in failed
                 and all(j!=job for job,_ in running.values())]
        write(LOG/'commitment.json',active={str(g):j for g,(j,_) in running.items()},
              pending=waiting,errors=[(*j,c) for j,c in failed.items()])
        if not waiting and not running:
            break
        time.sleep(12)


if __name__=='__main__':
    with (LOG/'commitment.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
