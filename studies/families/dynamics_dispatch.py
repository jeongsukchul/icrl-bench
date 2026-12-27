"""Per-seed device locks, verified transfers, and independent completion for each task."""
import subprocess as sub,fcntl,traceback
from dynamics_study import *
from fixed_sync import SSH,HOST,HOME,B,remote
from main_dispatch import inventory
from main_review_watch import log
def sync(c):
    files=set(c['files'])|{str(PLAN.relative_to(REPO)),B+'/reports/E253/manifest.json',B+'/reports/E253/registered.md'}
    files.update('studies/families/'+k for k in ('dynamics_a6000.sh','fixed_trial.py','cross_recheck.py','cross_suite.py','cross_success.py','parity_spec.py','prefix_spec.py','common.py'))
    sub.run(['rsync','-a','--timeout=45','--files-from=-','-e',' '.join(SSH),'./',HOST+':'+HOME+'/'],input='\n'.join(sorted(files))+'\n',text=True,check=True,timeout=150,cwd=REPO)
def outputs(i,s):
    for m in NEW:
        for sp in SPLITS:
            f=raw(i,s,m,sp)
            yield f
            yield f.with_suffix('.sha')
    for m in NEW[1:]:
        for ext in ('.json','.msgpack'):yield modeldir(i,s)/(m+ext)
def pull(i,s):
    stage=out(i)/'incoming'/str(s);stage.mkdir(exist_ok=True,parents=True)
    files=[str(f.relative_to(REPO)) for f in outputs(i,s)]
    h=sub.check_output(remote('sha256sum '+' '.join(files)),text=True,timeout=30)
    hashes={t.split()[1]:t.split()[0] for t in h.splitlines()}
    sub.run(['rsync','-a','--timeout=45','--files-from=-','-e',' '.join(SSH),HOST+':'+HOME+'/',str(stage)+'/'],input='\n'.join(files)+'\n',text=True,check=True,timeout=120)
    for f in files:
        assert digest(stage/f)==hashes[f]
        dst=REPO/f;dst.parent.mkdir(exist_ok=True,parents=True)
        if dst.exists():assert digest(dst)==hashes[f]
        else:(stage/f).replace(dst)
def run(i):
    lock=(out(i)/'dispatch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c=validate(i);kind=c['gpu']
    if out(i).with_suffix('.md').exists():return
    ticket=ROOT/f'chat/main-review/E{i}.json'
    if not ticket.exists():sub.run([sys.executable,str(P/'main_review_watch.py'),'enroll',f'E{i}',str(os.getpid())],check=True)
    if i==253:sync(c)
    todo=[s for s in c['seeds'] if not all(f.exists() for f in outputs(i,s))]
    live={};bad=[]
    while live or todo:
        for s,(idx,proc) in list(live.items()):
            ret=proc.poll()
            if ret is None:continue
            del live[s]
            if ret==8:todo.append(s);continue
            if ret:bad.append(s);log(f'E{i} s{s} error {ret}');continue
            if i==253:pull(i,s)
            assert all(f.exists() for f in outputs(i,s))
            log(f'E{i} s{s} retrieved 2 models and 6 per-split evaluations')
        if paused(i):raise SystemExit(8)
        if todo and not bad:
            avail=set(inventory(kind))-{idx for idx,_ in live.values()}
            for idx in (['3','1','2'] if i==253 else list('0245671')):
                if idx not in avail or not todo:continue
                s=todo.pop(0)
                args=remote(f'bash studies/families/dynamics_a6000.sh {idx} {s}') if i==253 else ['bash',str(P/'commit_gpu.sh'),idx,f'E{i}-{s}','dynamics_study.py',str(i)]
                log(f'E{i} s{s} {kind}-{idx} lock and assignment attempt')
                with (ROOT/f'logs/E{i}-{s}-dynamics.log').open('a') as f:live[s]=idx,sub.Popen(args,stdout=f,stderr=sub.STDOUT)
        if bad and not live:raise RuntimeError(bad)
        if live or todo:time.sleep(10)
    sub.run([sys.executable,str(P/'dynamics_report.py'),str(i)],check=True)
    log(f'E{i} report complete')
if __name__=='__main__':run(int(sys.argv[1]))
