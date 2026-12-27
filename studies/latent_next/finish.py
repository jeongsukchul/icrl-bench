"""One completion path per approved study. Never schedule any simulator or training job."""
import fcntl, os, subprocess, sys, time
from config_next import HERE, ROOT, SEEDS, STREAM, REPO, output, read, store, sha

def finalize(exp):
    jobs=[output(exp,s,sp,k) for s in SEEDS[exp]
          for sp,parts in (STREAM[exp].items() if exp=='E20' else
                           [(x,['goal','raw']) for x in ('dev','ID','OOD')]) for k in parts]
    deadline=time.monotonic()+1800
    while not all(p.exists() for p in jobs):
        if time.monotonic()>deadline or (ROOT/'STOP').exists():raise RuntimeError('Missing results or stop requested')
        time.sleep(3)
    print('all records present',exp,flush=True)
    def run(file,*args):
        return subprocess.run([sys.executable,'-B',str(HERE/file),*args],cwd=REPO,check=True)
    folder=ROOT/'reports'/exp
    if exp=='E20':
        run('gate_eval.py')
        run('verify_gate.py')
    else:
        run('probe.py')
        run('verify_probe.py')
        run('recheck_z.py')
    review=None
    if not (ROOT/'checks'/f'{exp}-review.md').is_file():
        review=subprocess.Popen(['bash',str(HERE/'review.sh'),exp],cwd=REPO)
    run('report_next.py',exp)
    try:
        up=subprocess.run(['bash',str(HERE/'upload.sh'),exp],cwd=REPO,timeout=150)
        print('W&B code',up.returncode,flush=True)
    except subprocess.TimeoutExpired:
        print('W&B timeout, serving the local report',flush=True)
    run('report_next.py',exp)
    run('notify_once.py')
    if review:
        print('review status',review.wait(),flush=True)
        run('report_next.py',exp)
    store(ROOT/'checks'/f'{exp}-published.json',dict(report=sha(ROOT/'reports'/f'{exp}.md'),
          registered=read(ROOT/'ready.json')[exp],files=len(jobs)))
if __name__=='__main__':
    os.umask(0o077)
    exp=sys.argv[1]
    assert exp in SEEDS
    with (ROOT/f'{exp}-finish.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        finalize(exp)
