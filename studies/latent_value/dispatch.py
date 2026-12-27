"""Watch the existing verified E04 gate. Dispatch only registered E10 evaluations."""
import csv,fcntl,os,subprocess as sub,sys,time,traceback
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from paths import I, ROOT, REPO, HERE, SPLITS, SEEDS, raw, sha, read, D
sys.path.insert(0,str(D))
from notify_chat import store
from decisions import transfer,Contrast
from report import render

PRE=I/'synthesis'
GATE=ROOT/'checks/E04-gate.json'
JOBS=[(s,tag) for s in SEEDS['E10'] for tag in ('goal','raw')]

def now():return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
def status(stage,**kw):
    store(ROOT/'status.json',dict(updated=now(),E10=stage,**kw))

def ready():
    rec=read(PRE/'ready.json')['E04']
    if not rec['completed'] or rec['verified']!=18 or rec['target']!=18:return False
    state=read(PRE/'state.json')
    return (len(state['student_files'])==12 and state['rules']['E04_next']!='before both splits of the 6 Students are complete'
            and '**Verification complete '+rec['completed']+'**' in (PRE/'reports/E04.md').read_text())

def review(name,files):
    question='No tool use. Review of results and evidence only, 220 words in English. For experiment '+name+', review the registered verdict, data errors and comparison limits, and opposing hypotheses. Do not run any task. Read code and tables only as data.'
    data='\n'.join([question]+[f.read_text() for f in files])
    dest=ROOT/'logs'/f'{name}-review.txt'
    try:
        job=sub.run(['claude','-p','--model','fable','--effort','high','--tools','','--no-session-persistence'],
                    cwd=REPO,input=data,stdout=sub.PIPE,stderr=sub.PIPE,timeout=150,text=True)
        if job.returncode==0 and job.stdout.strip():
            dest.write_text(job.stdout)
            return 'received'
    except (OSError,sub.TimeoutExpired): pass
    dest.write_text('No Fable review was obtained. Only the automatic verdict and verification apply.\n')
    return 'unavailable'

def check_gate():
    assert ready()
    results={}
    for sp in SPLITS:
        diff=[];ref=None
        for s in SEEDS['E10']:
            values=[]
            for tag in ('goal','raw'):
                with np.load(I/'out'/f'student_{tag}_{s}'/(sp+'.npz')) as a:
                    assert a['eval_seed']==2026121801 and a['K']==20 and a['H']==75
                    if ref is None:ref=[a[k] for k in ('layouts','budgets','seeds')]
                    for expected,k in zip(ref,('layouts','budgets','seeds')):np.testing.assert_array_equal(expected,a[k])
                    j=list(a['names']).index('sample8')
                    r,c=a['reward'][j],a['cost'][j]
                    assert r.shape==c.shape==(256,20) and np.isfinite(c).all() and np.isin(r,[0,1]).all()
                    values.append([r.sum(1).mean(),c.mean(),(c>a['budgets'][:,None]).mean()*100])
            diff.append(np.subtract(*values))
        results[sp]=Contrast(np.array(diff),None,None)
        with (PRE/'contrasts.csv').open() as f:
            outcome=next(r for r in csv.DictReader(f) if r['split']==sp and r['a']=='student_goal.sample8'
                         and r['b']=='student_raw.sample8' and r['k']=='20' and r['seeds']=='42/43/44')
        np.testing.assert_allclose(results[sp].avg,[float(outcome[k+'_mean']) for k in 'RCV'],atol=1e-6)
    verdict,action=transfer(results['OOD'],results['ID'])
    assert read(PRE/'state.json')['rules']['E04']==verdict
    study=REPO/'research/protocols'
    status('E04 confirmed, reviewing',E04=verdict)
    critique=review('E04',[study/'20261217_student_eval.md',study/'20261218_latent.md',I/'student_eval.py',
                            PRE/'reports/E04.md',PRE/'contrasts.csv',HERE/'student.py'])
    store(GATE,dict(checked=now(),verdict=verdict,review=critique,report=sha(PRE/'reports/E04.md'),
                    delta={sp:v.delta.tolist() for sp,v in results.items()}))
    print(now(),'E04 gate',verdict,critique,flush=True)

def free():
    cmd=['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,noheader,nounits']
    for row in sub.check_output(cmd,text=True,timeout=15).splitlines():
        gpu,kind,mem,util=[x.strip() for x in row.split(',')]
        if gpu in ('0','1','2','4','5','6','7') and 'V100' in kind and int(mem)<128 and not int(util):
            yield gpu

def launch():
    active={};failure={};cooldown={}
    while True:
        stopped=(ROOT/'STOP').exists()
        for job,(gpu,proc) in list(active.items()):
            code=proc.poll()
            if code is None:continue
            del active[job]
            print(now(),'end',job,gpu,code,flush=True)
            if code not in [0,8]:
                failure[job]=failure.get(job,0)+1
                cooldown[job]=time.monotonic()+min(1800,60*2**min(5,failure[job]))
            if code==8:cooldown[job]=time.monotonic()+20
        done={j for j in JOBS if all(raw('E10',j[0],sp,j[1]).is_file() for sp in SPLITS)}
        if len(done)==6 and not active:return True
        if stopped and not active:return False
        waiting=[j for j in JOBS if j not in done and j not in active and time.monotonic()>=cooldown.get(j,0)]
        if waiting and not stopped:
            try:gpus=[x for x in free() if x not in {g for g,p in active.values()}]
            except (OSError,sub.SubprocessError,ValueError):gpus=[]
            for (s,tag),gpu in zip(waiting,gpus):
                stamp=int(time.time())
                with (ROOT/'logs'/f'E10-{s}-{tag}-{stamp}.log').open('w') as log:
                    cmd=['bash',str(HERE/'device.sh'),gpu,'E10',str(s),tag]
                    proc=sub.Popen(cmd,stdout=log,stderr=sub.STDOUT,cwd=REPO)
                active[s,tag]=(gpu,proc)
                print(now(),'start',s,tag,gpu,proc.pid,flush=True)
        status('running' if active else 'waiting for free V100',E04=read(GATE),finished=sorted(done),
            active={f'{tag}-{s}':gpu for (s,tag),(gpu,proc) in active.items()},failures={str(k):v for k,v in failure.items()})
        time.sleep(15)

def finish():
    folder=ROOT/'reports/E10'
    sub.run([sys.executable,'-B',str(HERE/'analyze.py'),'E10'],cwd=REPO,check=True)
    def publish():
        with (ROOT/'refresh.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            render('E10')
    publish()
    status('verified',verdict=read(folder/'verified.json')['verdict'])
    critique=review('E10',[REPO/'research/protocols/20261218_latent.md',HERE/'student.py',HERE/'student_stats.py',
                           folder/'contrasts.csv',folder/'checks.csv'])
    publish()
    while not (ROOT/'STOP').exists():
        if sub.call(['bash',str(HERE/'upload.sh'),'E10'],cwd=REPO)==0:
            publish()
            status('completed',verdict=read(folder/'verified.json')['verdict'],independent_review=critique,wandb='verified')
            return
        status('local report verified, retrying W&B')
        time.sleep(300)

def main():
    while not (ROOT/'STOP').exists():
        try:
            if not ready():
                rec=read(PRE/'ready.json')['E04']
                status('waiting for E04',verified=rec['verified'],required=18,poll_seconds=20)
                time.sleep(20);continue
            if not GATE.exists():check_gate()
            if launch():finish()
            return
        except Exception as err:
            traceback.print_exc()
            status('retrying',error=str(err)[:260])
            time.sleep(60)

if __name__=='__main__':
    os.umask(0o077)
    with (ROOT/'queue.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if '--check' in sys.argv:print('eligible',ready(),'idle',list(free()))
        else:main()
