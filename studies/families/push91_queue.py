"""Private CPU workers for E91. Do not use CUDA or change other jobs."""
import concurrent.futures as futures
import fcntl, os, subprocess, time
from prefix_spec import ROOT, SEEDS, raw, modeldir, note

P = os.path.dirname(__file__)
LOG = ROOT/'logs'
def idle():
    with open('/proc/stat') as f:
        return {int(a[0][3:]):int(a[4]) for a in map(str.split,f)
                if a[0].startswith('cpu') and a[0][3:].isdigit()}

def worker(s,m,core):
    for _ in range(180):
        if not m.startswith('Adapt') or (modeldir(91,s)/'Adapt.json').exists():break
        time.sleep(2)
    for attempt in (1,2):
        if all(raw(91,s,m,sp).is_file() for sp in ('ID','OOD')):return
        log=LOG/f'E91-{m}-{s}-a{attempt}.log'
        if log.exists():continue
        with log.open('x') as f:
            rc=subprocess.call(['nice','-n','8','taskset','-c',str(core),os.environ['PY'],'-Bu',
                os.path.join(P,'push91_eval.py'),str(s),m],stdout=f,stderr=subprocess.STDOUT)
        log.with_suffix('.rc').write_text(str(rc))
        note(s,m,rc)
        if not rc:return
        time.sleep(20)
    raise RuntimeError((m,s))

if __name__=='__main__':
    lock=(LOG/'E91-queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a=idle()
    time.sleep(1)
    b=idle()
    cores=sorted(os.sched_getaffinity(0),key=lambda i:b[i]-a[i],reverse=True)
    jobs=[(s,m) for m in ['FMStudent','TruthStudent','SawyerFM','TruthBC','SawyerTruth',
        'BCPoint','BCGaussian','BCFM','AdaptPoint','AdaptGaussian','AdaptFM']
        for s in SEEDS if m!='SawyerTruth' or s==42]
    with futures.ThreadPoolExecutor(max_workers=min(len(cores),len(jobs))) as pool:
        runs=[]
        for i,(s,m) in enumerate(jobs):
            runs.append(pool.submit(worker,s,m,cores[i%len(cores)]))
            time.sleep(.4)
        for r in runs:r.result()
