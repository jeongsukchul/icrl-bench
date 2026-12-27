"""Run the two registered transfers under the existing V100 job locks."""
import fcntl
from pathlib import Path
import subprocess
import time
from common import ROOT, REPO, note, write
from belief_dispatch import available, paused
from belief_specs import raw

LOG=ROOT/'logs'
ORDER=[(e,s,k) for k in ('FM','Gaussian') for e in ('E65','E66') for s in (42,43,44)]


def done(e,s,k):
    return all(raw(e,s,k+v,sp).exists() for v in ('Frozen','Random','Adapt') for sp in ('ID','OOD'))


def main():
    running,failed={},{}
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
        pilots=[j for j in (ORDER[0],ORDER[3]) if not done(*j)]
        for gpu in (2,4,5,1,6,7,0):
            jobs=[job for job in pending if all(job[:2]!=r[:2] for r,_ in running.values())
                  and not any(p[0]==job[0] and p!=job for p in pilots)]
            if gpu in running or not jobs or not available(gpu):
                continue
            e,s,k=job=jobs[0]
            uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid',
                                          '--format=csv,noheader'],text=True).strip()
            log=LOG/f'transfer-{e}-{s}-{k}.log'
            with log.open('a') as out:
                cmd=['flock','-n','-E','8',str(LOG/f'{e}-{s}.worker.lock'),
                     'flock','-n','-E','8',str(Path.home()/f'.icrl-{uuid}.lock'),
                     'bash','studies/families/device.sh',str(gpu),f'{e}-{s}','actor_transfer.py',e,k]
                proc=subprocess.Popen(cmd,cwd=REPO,stdout=out,stderr=subprocess.STDOUT)
            running[gpu]=(job,proc)
            pending.remove(job)
            note('assigned',gpu,job)
        write(LOG/'transfer.json',active={str(g):j for g,(j,_) in running.items()},
              pending=pending,errors=[(*j,c) for j,c in failed.items()])
        if not running and (not pending or any(j in failed for j in pilots)):
            break
        time.sleep(8)


if __name__=='__main__':
    with (LOG/'transfer.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
