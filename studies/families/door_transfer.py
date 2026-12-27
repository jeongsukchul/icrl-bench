"""E241: intervene only on the score target. The generator still sees true interaction history."""
import fcntl, subprocess, itertools, concurrent.futures as cf
from door_student import mixture,restore, Policy, checkpoint
from door235 import ROOT,CASES,SEEDS,guard,run,write,torch,np,sys,os,Path,hashlib,json,time
P=Path(__file__).resolve().parent
REPO=P.parents[1]
D=ROOT/'reports/E241'
RAW=ROOT/'raw/E241'
ES=2026125240
SOURCE=ROOT/'raw/E240-trials.json'
REFERENCE=('DPT','ASTEROID','FM','FMVerify','FMZero')
GENERATORS=('Gaussian','GMM4')
NAMES=tuple(g+rule for g in GENERATORS for rule in ('','Verify','Zero'))
ALL=REFERENCE+NAMES
JOBS=list(itertools.product(SEEDS,NAMES))
def halted():
    return any((d/t).exists() for d in (REPO,ROOT.parent,ROOT,D,ROOT/'chat') for t in ('STOP','PAUSE')) or (REPO/'research/PAUSE_AUTONOMY').exists()
def log(msg):
    line=time.strftime('%Y-%m-%d %H:%M:%S KST')+' | E241 '+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==json.loads((ROOT/'reports/E240/check.json').read_text())['sha256'][SOURCE.name]
    paths=[SOURCE,D/'registered.md',Path(__file__),P/'door235.py',P/'door_student.py',P/'door_data.py',ROOT/'door/door_physics235.py']
    paths += [checkpoint(s,n) for s in SEEDS for n in ('DPT','ASTEROID','FM','Gaussian','GMM4','Controller','Evidence')]
    return dict(experiment_id='E241',comparison_suite='door241',comparison_variable='generator_and_score',baseline='ASTEROID',
        methods=list(ALL),reused=list(REFERENCE),attempt=1,seeds=list(SEEDS),eval_seed=ES,training_budget='E235 frozen, zero new updates',
        evaluation_protocol='K1 H20 full within-trial history, independent trials, ID12 OOD34 x5',
        primary='OOD per-generator Verify vs first and Zero',tags=['E241','icrl-comparison','frozen','door'],
        expected=7590,new_trials=4140,cases=[list(v) for v in CASES],sha256={str(f.relative_to(REPO)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths})
def path(s,name,i):return RAW/f'{s}-{name}-{i:03}.json'
class Traced:
    def __init__(self,s,name):
        self.generator=next(g for g in GENERATORS if name.startswith(g))
        self.rule=name[len(self.generator):]
        self.net=restore(s,self.generator)
        self.ctrl=restore(s,'Controller')
        self.ev=restore(s,'Evidence')
        self.trace=[]
    @torch.inference_mode()
    def __call__(self,x,h,n):
        xt=torch.from_numpy(x)[None]
        ht=torch.from_numpy(h)[None]
        mu,ls,w=mixture(self.net(xt,ht,torch.tensor([n])))
        # Fixed-size draws independent of candidate scores and controller decisions.
        u=torch.rand(4)
        noise=torch.randn(4,12)
        k=torch.searchsorted(w.softmax(1)[0].cumsum(0),u,right=True).clamp_max(w.shape[1]-1)
        z=mu[0,k]+ls[0,k].exp()*noise
        best=0
        if self.rule and n:
            past=ht[0,:n]
            inp=torch.cat([z[:,None,:].expand(-1,n,-1),past[None,:,:-12].expand(4,-1,-1)],2)
            target=past[None,:,-12:] if self.rule=='Verify' else 0.
            err=(self.ev(inp)-target).square().mean((1,2))
            assert torch.isfinite(err).all()
            best=int(err.argmin())
        a=self.ctrl(torch.cat([xt,z[best:best+1]],1))[0].numpy()
        self.trace.append([int(n),hashlib.sha256(a.tobytes()).hexdigest(),best,
          hashlib.sha256(u.numpy().tobytes()+noise.numpy().tobytes()).hexdigest(),
          hashlib.sha256(z.numpy().tobytes()).hexdigest()])
        return a
def worker(s,name):
    assert json.loads((D/'manifest.json').read_text())==meta()
    obj=Traced(s,name)
    with Policy(obj).install():
        for i,(split,key,trial) in enumerate(CASES):
            if halted():raise SystemExit(8)
            dest=path(s,name,i)
            if dest.exists():continue
            obj.trace=[]
            y=run(None,key,ES+i)
            assert len(obj.trace)==y['attempts']
            write(dest,dict(method=name,seed=s,split=split,obj=key,trial=trial,eval_seed=ES+i,trace=obj.trace,**y))
            print(time.strftime('%T'),name,s,i,key,flush=True)
def launch(args):
    s,name=args
    with (ROOT/'logs'/f'E241-{s}-{name}.log').open('a') as f:
        return subprocess.call([sys.executable,'-Bu',__file__,str(s),name],stdout=f,stderr=subprocess.STDOUT)
def pipeline():
    with (D/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (D.with_suffix('.md')).exists() and not halted()
        log('CPU frozen evaluation started. Reusing E240 random numbers and controls. Gaussian and GMM4 scored identically. Additional training 0.')
        with cf.ThreadPoolExecutor(max_workers=18) as pool:
            jobs={pool.submit(launch,j):j for j in JOBS}
            while True:
                pending=[f for f in jobs if not f.done()]
                count=len(list(RAW.glob('*.json')))
                bad=[jobs[f] for f in jobs if f.done() and f.result()!=0]
                status=f'{count}/4140 trials saved, running processes {len(pending)}, abnormal exits {bad}'
                log(status)
                (D/'status.md').write_text('# E241 Ambiguous Door\n\n'+time.strftime('%F %T KST')+' · '+status+'\n\n[Design](registered.md)\n')
                if not pending:break
                cf.wait(pending,timeout=60)
        if halted():raise SystemExit(8)
        assert not bad and count==4140
        subprocess.run([sys.executable,'-Bu',str(P/'door_transfer_finish.py')],check=True)
if __name__=='__main__':
    if sys.argv[1]=='register':
        assert not (D/'manifest.json').exists() and not halted()
        write(D/'manifest.json',meta())
    elif sys.argv[1]=='pipeline':pipeline()
    else:worker(int(sys.argv[1]),sys.argv[2])
