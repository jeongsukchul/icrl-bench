"""E240: intervene only on the score target. The FM encoder still sees true interaction history."""
import fcntl, subprocess, itertools, concurrent.futures as cf
from door_student import actor, Policy, checkpoint
from door235 import ROOT,CASES,SEEDS,guard,run,write,torch,np,sys,os,Path,hashlib,json,time
P=Path(__file__).resolve().parent
REPO=P.parents[1]
D=ROOT/'reports/E240'
RAW=ROOT/'raw/E240'
ES=2026125240
NAMES=('DPT','ASTEROID','FM','FMVerify','FMZero')
JOBS=list(itertools.product(SEEDS,NAMES))
def halted():
    return any((d/t).exists() for d in (REPO,ROOT.parent,ROOT,D,ROOT/'chat') for t in ('STOP','PAUSE')) or (REPO/'research/PAUSE_AUTONOMY').exists()
def log(msg):
    line=time.strftime('%Y-%m-%d %H:%M:%S KST')+' | E240 '+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    paths=[D/'registered.md',Path(__file__),P/'door235.py',P/'door_student.py',P/'door_data.py',ROOT/'door/door_physics235.py']
    paths += [checkpoint(s,n) for s in SEEDS for n in ('DPT','ASTEROID','FM','Controller','Evidence')]
    return dict(experiment_id='E240',comparison_suite='door240',comparison_variable='scoring_target',baseline='ASTEROID',
        methods=list(NAMES),attempt=1,seeds=list(SEEDS),eval_seed=ES,training_budget='E235 frozen, zero new updates',
        evaluation_protocol='K1 H20 full within-trial history, independent trials, ID12 OOD34 x5',
        primary='OOD FMVerify - FMZero, after FMVerify - FM replication',tags=['E240','icrl-comparison','frozen','door'],
        expected=3450,cases=[list(v) for v in CASES],sha256={str(f.relative_to(REPO)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths})
def path(s,name,i):return RAW/f'{s}-{name}-{i:03}.json'
class Traced:
    def __init__(self,s,name):
        self.base=actor(s,'FMVerify' if name=='FMZero' else name)
        self.zero=name=='FMZero'
        self.trace=[]
    @torch.inference_mode()
    def __call__(self,x,h,n):
        if not self.zero:
            a=self.base(x,h,n)
        else:
            # Match the original batched sampler, including the empty history path.
            xt=torch.from_numpy(x)[None];ht=torch.from_numpy(h)[None];nt=torch.tensor([n])
            z=torch.randn(4,12)
            for j in range(8):
                z=z+self.base.net(xt.expand(4,-1),ht.expand(4,-1,-1),nt.expand(4),z,torch.full((4,1),j/8.))/8
            best=0
            if n:
                past=ht[0,:n,:-12]
                inputs=torch.cat([z[:,None,:].expand(-1,n,-1),past[None,:,:].expand(4,-1,-1)],2)
                err=self.base.ev(inputs).square().mean((1,2))
                assert torch.isfinite(err).all()
                best=int(err.argmin())
            self.base.choices.append(best)
            a=self.base.ctrl(torch.cat([xt,z[best:best+1]],1))[0].numpy()
        self.trace.append([int(n),hashlib.sha256(a.tobytes()).hexdigest(),self.base.choices[-1] if self.base.choices else None])
        return a
def worker(s,name):
    assert json.loads((D/'manifest.json').read_text())==meta()
    obj=Traced(s,name)
    with Policy(obj).install():
        for i,(split,key,trial) in enumerate(CASES):
            if halted():raise SystemExit(8)
            dest=path(s,name,i)
            if dest.exists():continue
            obj.trace=[];obj.base.choices=[]
            y=run(None,key,ES+i)
            assert len(obj.trace)==y['attempts']
            write(dest,dict(method=name,seed=s,split=split,obj=key,trial=trial,eval_seed=ES+i,trace=obj.trace,**y))
            print(time.strftime('%T'),name,s,i,key,flush=True)
def launch(args):
    s,name=args
    with (ROOT/'logs'/f'E240-{s}-{name}.log').open('a') as f:
        return subprocess.call([sys.executable,'-Bu',__file__,str(s),name],stdout=f,stderr=subprocess.STDOUT)
def pipeline():
    with (D/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (D.with_suffix('.md')).exists() and not halted()
        log('Starting CPU frozen evaluation. 3 existing seeds, new evaluation randomness. Scoring with actual observed displacement versus the zero vector. Additional training 0.')
        with cf.ThreadPoolExecutor(max_workers=15) as pool:
            jobs={pool.submit(launch,j):j for j in JOBS}
            while True:
                pending=[f for f in jobs if not f.done()]
                count=len(list(RAW.glob('*.json')))
                bad=[jobs[f] for f in jobs if f.done() and f.result()!=0]
                status=f'{count}/3450 trials saved, running processes {len(pending)}, abnormal exits {bad}'
                log(status)
                (D/'status.md').write_text('# E240 Ambiguous Door\n\n'+time.strftime('%F %T KST')+' · '+status+'\n\n[Design](registered.md)\n')
                if not pending:break
                cf.wait(pending,timeout=60)
        if halted():raise SystemExit(8)
        assert not bad and count==3450
        subprocess.run([sys.executable,'-Bu',str(P/'door_outcome_finish.py')],check=True)
if __name__=='__main__':
    if sys.argv[1]=='register':
        assert not (D/'manifest.json').exists() and not halted()
        write(D/'manifest.json',meta())
    elif sys.argv[1]=='pipeline':pipeline()
    else:worker(int(sys.argv[1]),sys.argv[2])
