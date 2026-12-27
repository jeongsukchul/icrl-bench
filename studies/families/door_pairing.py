"""E260: observational feedback in both generator and scoring."""
import fcntl, subprocess, itertools, concurrent.futures as cf
from door_student import actor, Policy, checkpoint
from door235 import ROOT,CASES,SEEDS,guard,run,write,torch,np,sys,os,Path,hashlib,json,time
P=Path(__file__).resolve().parent
REPO=P.parents[1]
D=ROOT/'reports/E260'
RAW=ROOT/'raw/E260'
ES=2026135258
GENERATORS=('FM','Gaussian','GMM4')
NAMES=('DPT','ASTEROID')+tuple(g+r for g in GENERATORS for r in ('','Verify','Zero'))
REF=NAMES
NEW=tuple(g+'Average' for g in GENERATORS)
NAMES=REF+NEW
JOBS=list(itertools.product(SEEDS,NEW))
SOURCE=ROOT/'raw/E258-trials.json'
OLD=ROOT/'reports/E258'
def halted():
    return any((d/t).exists() for d in (REPO,ROOT.parent,ROOT,D,ROOT/'chat') for t in ('STOP','PAUSE')) or (REPO/'research/PAUSE_AUTONOMY').exists()
def log(msg):
    line=time.strftime('%Y-%m-%d %H:%M:%S KST')+' | E260 '+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    prior=json.loads((OLD/'manifest.json').read_text())
    check=json.loads((OLD/'check.json').read_text())
    assert check['sha256'][SOURCE.name]==hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert prior['cases']==[list(v) for v in CASES] and prior['eval_seed']==ES and prior['methods']==list(REF)
    for rel,h in prior['sha256'].items():
        assert hashlib.sha256((REPO/rel).read_bytes()).hexdigest()==h,rel
    paths=[OLD/'manifest.json',OLD/'check.json',SOURCE,P/'door_generalization.py',D/'registered.md',P/'door_pairing_finish.py',P/'door_outcome.py',P/'door_observed.py',P/'door_transfer.py',Path(__file__),P/'door235.py',P/'door_student.py',P/'door_data.py',ROOT/'door/door_physics235.py']
    paths += [checkpoint(s,n) for s in SEEDS for n in ('DPT','ASTEROID',*GENERATORS,'Controller','Evidence')]
    return dict(experiment_id='E260',comparison_suite='door260',comparison_variable='paired_vs_average_target',baseline='ASTEROID',
        methods=list(NAMES),attempt=1,seeds=list(SEEDS),eval_seed=ES,training_budget='E235 frozen, zero new updates',
        evaluation_protocol='K1 H20 full within-trial history, independent trials, ID12 OOD34 x5',
        primary='OOD Verify - Average for each of FM, Gaussian, GMM4',tags=['E260','icrl-comparison','frozen','door'],
        template='verdict, paired contrasts, full attempt curves, W&B',trigger='all trials and empty-history match',expected=9660,new_trials=2070,cases=[list(v) for v in CASES],sha256={str(f.relative_to(REPO)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths})
def path(s,name,i):return RAW/f'{s}-{name}-{i:03}.json'
from door_observed import Observed, R, patch
from door_generalization import policy_trace

def choose(pred,y):
    avg=y.mean(0,keepdim=True)
    loss=(pred-avg).square().mean((1,2))
    assert torch.isfinite(loss).all()
    return int(loss.argmin())

class Average:
    # Reuse the frozen Verify actor and intercept its predicted responses.
    # Neither drawing proposals nor computing the generator's context changes.
    def __init__(self,s,name):
        self.ref=policy_trace(s,name.removesuffix('Average')+'Verify')
        self.actor=getattr(self.ref,'base',self.ref)
        self.actor.ev.register_forward_hook(self.capture)
        self.reset()
    def reset(self):
        self.trace=[];self.paired=[];self.ref.trace=[]
        if hasattr(self.actor,'choices'):self.actor.choices=[]
    def capture(self,module,args,result):
        self.z=args[0][:,0,:12]
        self.pred=result
    @torch.inference_mode()
    def __call__(self,x,h,n):
        self.pred=None
        a=self.ref(x,h,n)
        original=self.ref.trace[-1]
        self.paired.append(original)
        step=list(original)
        if n:
            y=torch.from_numpy(h[:n,-12:])
            assert self.pred.shape==(4,n,12)
            assert int((self.pred-y).square().mean((1,2)).argmin())==original[2]
            pick=choose(self.pred,y)
            if pick!=original[2]:
                assert n>=2
                inp=torch.cat([torch.from_numpy(x)[None],self.z[pick:pick+1]],1)
                a=self.actor.ctrl(inp)[0].numpy()
                step[1:3]=[hashlib.sha256(a.tobytes()).hexdigest(),pick]
        self.trace.append(step)
        return a

def worker(s,name):
    assert (s,name) in JOBS
    assert json.loads((D/'manifest.json').read_text())==meta()
    obj=Average(s,name)
    with Policy(obj).install():
        for i,(split,key,trial) in enumerate(CASES):
            if halted():raise SystemExit(8)
            dest=path(s,name,i)
            if dest.exists():
                cached=json.loads(dest.read_text())
                assert (cached['eval_seed'],cached['method'],cached['seed'])==(ES+i,name,s)
                continue
            obj.reset()
            if hasattr(obj,"base"):obj.base.choices=[]
            sensor=Observed()
            with patch.object(R,'adapt_from_history',sensor):
                y=run(None,key,ES+i)
            assert len(sensor.cache)==obj.trace[-1][0]
            assert len(obj.trace)==y['attempts']
            write(dest,dict(method=name,seed=s,split=split,obj=key,trial=trial,eval_seed=ES+i,trace=obj.trace,paired=obj.paired,**y))
            print(time.strftime('%T'),name,s,i,key,flush=True)
def launch(args):
    s,name=args
    with (ROOT/'logs'/f'E260-{s}-{name}.log').open('a') as f:
        return subprocess.call([sys.executable,'-Bu',__file__,str(s),name],stdout=f,stderr=subprocess.STDOUT)
def pipeline():
    with (D/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if halted():raise SystemExit(8)
        if (D/'check.json').exists() and D.with_suffix('.md').exists():
            from finalize import finalize
            finalize('E260','E260')
            return
        assert json.loads((D/'manifest.json').read_text())==meta()
        log('Starting CPU frozen evaluation. 3 frozen seeds. E258 evaluation randomness reused, contact-paired scoring versus mean scoring. Additional training 0.')
        with cf.ThreadPoolExecutor(max_workers=9) as pool:
            jobs={pool.submit(launch,j):j for j in JOBS}
            while True:
                pending=[f for f in jobs if not f.done()]
                count=len(list(RAW.glob('*.json')))
                bad=[jobs[f] for f in jobs if f.done() and f.result()!=0]
                status=f'{count}/2070 trials saved, incomplete combinations {len(pending)}, abnormal exits {bad}'
                log(status)
                (D/'status.md').write_text('# E260 Ambiguous Door\n\n'+time.strftime('%F %T KST')+' · '+status+'\n\n[Design](registered.md)\n')
                if not pending:break
                cf.wait(pending,timeout=60)
        if halted():raise SystemExit(8)
        assert not bad and count==2070
        subprocess.run([sys.executable,'-Bu',str(P/'door_pairing_finish.py')],check=True)
if __name__=='__main__':
    if sys.argv[1]=='register':
        assert not (D/'manifest.json').exists() and not halted()
        assert (D/'registered.md').read_bytes()==(REPO/'research/protocols/20261222_door_pairing.md').read_bytes()
        write(D/'manifest.json',meta())
    elif sys.argv[1]=='pipeline':pipeline()
    else:worker(int(sys.argv[1]),sys.argv[2])
