"""CPU-only Meta-World rollouts with independent estimator branches."""
from feedback_spec import *
from push91_queue import idle
import concurrent.futures as futures
import fcntl, os, subprocess, sys, time

log=ROOT/'logs'
def worker(s,k,core):
    if all(raw(112,s,b+k,sp).exists() for b in BRANCHES for sp in SPLITS):return
    if any(not x.with_suffix('.rc').exists() for x in log.glob(f'E112-{s}-{k}-*.log')):return
    p=log/f'E112-{s}-{k}-{int(time.time())}.log'
    with p.open('x') as out:
        rc=subprocess.call(['nice','-n','8','taskset','-c',str(core),sys.executable,'-Bu',
                            'feedback_run.py',str(s),'112',k],stdout=out,stderr=subprocess.STDOUT)
    p.with_suffix('.rc').write_text(str(rc))
    note(s,k,core,rc)


if __name__=='__main__':
    lock=(log/'E112-queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a=idle()
    time.sleep(1)
    b=idle()
    cores=sorted(os.sched_getaffinity(0),key=lambda i:(i>=56,b[i]-a[i]),reverse=True)
    jobs=[(s,k) for k in ('FM','Gaussian','Point') for s in SEEDS]
    with futures.ThreadPoolExecutor(min(len(jobs),len(cores))) as pool:
        results=[]
        for j,(s,k) in enumerate(jobs):
            results.append(pool.submit(worker,s,k,cores[j%len(cores)]))
            time.sleep(.65)
        for r in results:r.result()
