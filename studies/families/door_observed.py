"""E256: observational feedback in both generator and scoring."""
import fcntl, subprocess, itertools, concurrent.futures as cf
from door_student import actor, Policy, checkpoint
from door235 import ROOT,CASES,SEEDS,guard,run,write,torch,np,sys,os,Path,hashlib,json,time
P=Path(__file__).resolve().parent
REPO=P.parents[1]
D=ROOT/'reports/E256'
RAW=ROOT/'raw/E256'
ES=2026125240
NAMES=('DPT','ASTEROID','FM','FMVerify','FMZero')
JOBS=list(itertools.product(SEEDS,NAMES))
def halted():
    return any((d/t).exists() for d in (REPO,ROOT.parent,ROOT,D,ROOT/'chat') for t in ('STOP','PAUSE')) or (REPO/'research/PAUSE_AUTONOMY').exists()
def log(msg):
    line=time.strftime('%Y-%m-%d %H:%M:%S KST')+' | E256 '+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    paths=[D/'registered.md',P/'door_observed_finish.py',P/'door_outcome.py',Path(__file__),P/'door235.py',P/'door_student.py',P/'door_data.py',ROOT/'door/door_physics235.py']
    paths += [checkpoint(s,n) for s in SEEDS for n in ('DPT','ASTEROID','FM','Controller','Evidence')]
    return dict(experiment_id='E256',comparison_suite='door256',comparison_variable='observed_cloud_score',baseline='ASTEROID',
        methods=list(NAMES),attempt=1,seeds=list(SEEDS),eval_seed=ES,training_budget='E235 frozen, zero new updates',
        evaluation_protocol='K1 H20 full within-trial history, independent trials, ID12 OOD34 x5',
        primary='OOD FMVerify - FMZero, after FMVerify - FM replication',tags=['E256','icrl-comparison','frozen','door'],
        template='verdict, paired contrasts, full attempt curves, W&B',trigger='all trials and empty-history match',expected=3450,cases=[list(v) for v in CASES],sha256={str(f.relative_to(REPO)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths})
def path(s,name,i):return RAW/f'{s}-{name}-{i:03}.json'
from door_outcome import Traced
from door_data import R, history
from unittest.mock import patch
from scipy.spatial import cKDTree

class Observed:
    # Cache the first observation after each successful contact, even on a later miss.
    def __init__(self):
        self.cache=[]
    def __call__(self,model,P,pcs,actions,flows,**kw):
        n=len(pcs)
        assert n==len(actions) and n in (len(self.cache),len(self.cache)+1)
        if n>len(self.cache):
            prior=pcs[-1]
            assert P.shape==prior.shape and P.shape[1]==3
            _,indices=cKDTree(P).query(prior,workers=1)
            delta=P[indices]-prior
            assert np.isfinite(delta).all()
            self.cache.append(delta)
        return history(model,P,pcs,actions,self.cache)
def worker(s,name):
    assert json.loads((D/'manifest.json').read_text())==meta()
    obj=Traced(s,name)
    with Policy(obj).install():
        for i,(split,key,trial) in enumerate(CASES):
            if halted():raise SystemExit(8)
            dest=path(s,name,i)
            if dest.exists():
                cached=json.loads(dest.read_text())
                assert (cached['eval_seed'],cached['method'],cached['seed'])==(ES+i,name,s)
                continue
            obj.trace=[];obj.base.choices=[]
            sensor=Observed()
            with patch.object(R,'adapt_from_history',sensor):
                y=run(None,key,ES+i)
            assert len(sensor.cache)==obj.trace[-1][0]
            assert len(obj.trace)==y['attempts']
            write(dest,dict(method=name,seed=s,split=split,obj=key,trial=trial,eval_seed=ES+i,trace=obj.trace,**y))
            print(time.strftime('%T'),name,s,i,key,flush=True)
def launch(args):
    s,name=args
    with (ROOT/'logs'/f'E256-{s}-{name}.log').open('a') as f:
        return subprocess.call([sys.executable,'-Bu',__file__,str(s),name],stdout=f,stderr=subprocess.STDOUT)
def pipeline():
    with (D/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if halted():raise SystemExit(8)
        if (D/'check.json').exists() and D.with_suffix('.md').exists():
            from finalize import finalize
            finalize('E256','E256')
            return
        assert json.loads((D/'manifest.json').read_text())==meta()
        log('Starting CPU frozen evaluation. Same 3 seeds and evaluation randomness as E240. Scoring with point-cloud-based observed displacement versus the zero vector. Additional training 0.')
        with cf.ThreadPoolExecutor(max_workers=15) as pool:
            jobs={pool.submit(launch,j):j for j in JOBS}
            while True:
                pending=[f for f in jobs if not f.done()]
                count=len(list(RAW.glob('*.json')))
                bad=[jobs[f] for f in jobs if f.done() and f.result()!=0]
                status=f'{count}/3450 trials saved, running processes {len(pending)}, abnormal exits {bad}'
                log(status)
                (D/'status.md').write_text('# E256 Ambiguous Door\n\n'+time.strftime('%F %T KST')+' · '+status+'\n\n[Design](registered.md)\n')
                if not pending:break
                cf.wait(pending,timeout=60)
        if halted():raise SystemExit(8)
        assert not bad and count==3450
        subprocess.run([sys.executable,'-Bu',str(P/'door_observed_finish.py')],check=True)
if __name__=='__main__':
    if sys.argv[1]=='register':
        assert not (D/'manifest.json').exists() and not halted()
        write(D/'manifest.json',meta())
    elif sys.argv[1]=='pipeline':pipeline()
    else:worker(int(sys.argv[1]),sys.argv[2])
