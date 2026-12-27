"""Queue the approved, non-overlapping paired actor evaluations and collect remote reports."""
from common import *
import subprocess,sys,fcntl
HERE=Path(__file__).resolve().parent
REMOTE=HERE/'e29_remote.sh'
WAIT=12
def run(*cmd):
    return subprocess.run(['bash',*map(str,cmd)],check=False).returncode

def completed(group,s):
    return all((ROOT/'pieces'/f'E29-{group}-{s}-{sp}.npz').exists() for sp in SPLITS)
def done(s,stage):
    return (ROOT/'models'/f'E29-{s}'/stage/'fit.json').exists()

def local(s):
    gpu=s-38
    while not completed('Raw',s):
        wait()
        if not all(done(s,d) for d in ('models/gaussian','models/fm','teacher')):continue
        for trial in range(2):
            rc=run(HERE/'device.sh',gpu,f'E29-{s}','e29_play.py','Raw')
            note('Raw',s,'attempt',trial+1,rc)
            if rc in (0,8):break
            time.sleep(15)
        if rc not in (0,8):raise RuntimeError((s,rc))
    note('raw completed',s)

def wait():
    if (ROOT/'STOP').exists() or (ROOT/'PAUSE').exists():raise SystemExit(8)
    if time.monotonic()-begin>18000:raise TimeoutError()
    time.sleep(WAIT)
def remote():
    sent={}
    while True:
        wait()
        if run(REMOTE,'sync'):continue
        if all(completed(g,s) for g in ('Z','Bridge') for s in (42,43,44)):break
        for g,gpu in [('Z',2),('Bridge',3)]:
            for s in (42,43,44):
                if completed(g,s):continue
                files=sorted((ROOT/'a6000').glob(f'{g}-{s}-*.log'))
                if files:
                    last=files[-1].with_suffix('.rc')
                    if not last.exists():break
                    rc=int(last.read_text())
                    if rc==0:break
                    if rc!=8 and len(files)>=2:
                        note('review required',g,s,rc)
                        break
                elif s==42:break
                if g=='Bridge' and not (done(s,'models/fm') and done(s,'models/gaussian')):break
                if time.time()-sent.get((g,s),0)<90:break
                if g=='Bridge' and run(REMOTE,'xy',s):break
                sent[g,s]=time.time()
                note('start remote',g,gpu,s)
                run(REMOTE,'start',gpu,s,g)
                break
    note('A6000 evaluations received')
if __name__=='__main__':
    begin=time.monotonic()
    who=sys.argv[1]
    lock=(ROOT/'logs'/f'E29-{who}.queue').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if who=='remote':remote()
    else:local(int(who))
