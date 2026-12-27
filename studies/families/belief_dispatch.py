"""Fill only released, idle, registered V100 slots. Preserve partial results."""
import time,os,subprocess,fcntl,sys
from common import note,ROOT,REPO,SPLITS,write
from belief_specs import methods,base,raw,SPECS,SEEDS
logs=ROOT/'logs'
def complete(e,s):
    return all((base(e,s)/(m+'.json')).exists() if e=='E61' else all(raw(e,s,m,p).exists() for p in SPLITS)
               for m in methods(e))
def available(i):
    if subprocess.run(['tmux','has-session','-t',f'=belief-{i}'],capture_output=True).returncode==0:return False
    cmd=['nvidia-smi','-i',str(i),'--format=csv,noheader,nounits']
    return int(subprocess.check_output(cmd+['--query-gpu=memory.used']))<128 and not subprocess.check_output(cmd+['--query-compute-apps=pid']).strip()
def paused():return any((p/f).exists() for p in (ROOT,ROOT.parent,REPO) for f in ('STOP','PAUSE'))
def work(only=None):
    order=[('E58',44),('E57',43),('E57',44),('E59',42),('E60',42),('E61',42),('E56',43),('E56',44)]
    order+= [(e,s) for s in SEEDS for e in SPECS if (e,s) not in order]
    if only:
        assert only in SPECS
        order=[(only,s) for s in SEEDS]
    workers={};failed=set()
    while not paused():
        for g,(job,proc) in list(workers.items()):
            if proc.poll() is None:continue
            if proc.returncode not in (0,8):failed.add(job)
            note('exit',g,job,proc.returncode)
            del workers[g]
        todo=[job for job in order if job not in failed and not complete(*job) and job not in [w[0] for w in workers.values()]]
        write(logs/('belief_dispatch.json' if not only else f'belief_dispatch_{only}.json'),active={str(g):job for g,(job,_) in workers.items()},pending=todo,errors=sorted(failed))
        if not todo and not workers:break
        for g in (0,1,2,4,5,6,7):
            if not todo or g in workers or not available(g):continue
            for e,s in todo:
                if e=='E61' and len(list(base(e,s).glob('data*.npz')))<50:continue
                # The per-seed worker lock also covers the initial tmux workers.
                with (logs/f'{e}-{s}.worker.lock').open('a') as lock:
                    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                with (logs/f'belief-{e}-{s}.log').open('a') as out:
                    proc=subprocess.Popen(['bash','studies/families/belief_queue.sh',str(g),f'{e}:{s}'],
                                          cwd=REPO,stdout=out,stderr=subprocess.STDOUT)
                note('start',g,e,s)
                workers[g]=((e,s),proc)
                todo.remove((e,s))
                break
        time.sleep(5 if only else 15)
def push_eval(s):
    for m in methods('E61'):
        target=base('E61',s)/(m+'.json')
        while not target.exists():
            if paused():return
            time.sleep(20)
        if all(raw('E61',s,m,p).exists() for p in SPLITS):continue
        start=7*(s-42)
        subprocess.run(['taskset','-c',f'{start}-{start+4}',sys.executable,'-Bu',
                        'studies/families/belief_train.py',str(s),'E61',m],cwd=REPO,check=True,
                        env={**os.environ,'BELIEF_CPU_EVAL':'1','CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu'})
if __name__=='__main__':
    with (logs/f'belief_dispatch_{sys.argv[1]}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='gpu':work()
        elif sys.argv[1]=='E62':work('E62')
        else:push_eval(int(sys.argv[1]))
