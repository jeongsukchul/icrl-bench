"""Last-round collection intervention in controlled Push Bar."""
import bar_matched as src
import bar_bank as base
from bar_matched import (REPO,ROOT,P,SEEDS,METHODS,FITS,GRID,read,write,digest,paused,out,label,mode,family)
import numpy as np
from pathlib import Path
import sys,os,fcntl,json,time,itertools,subprocess as sub,traceback
from concurrent.futures import ProcessPoolExecutor
D=out(317)
PLAN=REPO/'research/protocols/20261222_push_branch.md'
ES={'ID':2027360317,'OOD':2027370317}
SPLITS=tuple(ES)
SIZES={'train':384,'ID':256,'OOD':256}
TRAIN=2027350317
from fixed_sync import SSH,HOST
from concurrent.futures import ThreadPoolExecutor
SEEDS=(84,85,86,87,88,89)
METHODS=('ASTEROID','DPT','DPTMask','ASTEROIDMask','Self','Near','Far')
GPU=P/'bar_branch_gpu.py'
REMOTE='icrl_push_317'
INPUT=D/'input.npz'
BANK=ROOT/'raw/E317'
def dst(s):return ROOT/'raw'/f'E317-{s}.npz'
def paths():return [dst(s) for s in SEEDS]
def log(msg):
    line=time.strftime('%F %T KST | E317 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    files=[PLAN,Path(__file__),GPU,P/'bar_branch_report.py',P/'shape_publish.py',P/'fixed_sync.py',
           P/'bar_bank.py',P/'bar_matched.py',src.D/'manifest.json',src.D/'train.npz']
    return dict(experiment_id='E317',baseline='ASTEROID',comparison_suite='push_branch',comparison_variable='last_collection',
        methods=list(METHODS),seeds=list(SEEDS),train_seed=TRAIN,eval_seed=ES,bootstrap_seed=2027380317,
        training_budget='384 labels, 1200x128, 42 fits',attempt=1,tags=['E317','icrl-comparison','push-branch'],
        primary='OOD Near-Self at 5 and 7',
        threshold='mean>=5pp lower>0, both device groups, ID positive, near/far reversal and positive interaction lower bound. upper<5 rejects 5pp',
        expected=len(paths()),K=2,H=500,retained_history=True,trials_per_split=256,evaluation_protocol=SPLITS,protocol=digest(PLAN),
        trigger='896 physical worlds, 6 seed archives, 42 fits and 420 eval arms',template='paired complete adaptation curves',
        gpu='V100 84-86, A6000 87-89',files={str(f.relative_to(REPO)):digest(f) for f in files})
def guard():
    if paused(317):raise SystemExit(8)
def verify():
    guard()
    src.verify()
    assert digest(D/'registered.md')==digest(PLAN)
    assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
def inputs(sp,i):
    if sp=='train':
        r=np.random.default_rng(TRAIN+i)
        return r.uniform(-1,1),r.uniform([-.075,.60,-.1],[.075,.70,.1])
    r=np.random.default_rng(ES['ID']+2*(i//2))
    lo=.25+.375*((i//2)%2)
    z=r.choice([-1,1])*r.uniform(lo,lo+.375,2)[i%2]
    u=r.uniform(-1,1)
    x=.075*u if sp=='ID' else np.sign(u)*(.075+.025*abs(u))
    return z,np.array([x,r.uniform(.60,.70),r.uniform(-.1,.1)])
def setup():
    base.inputs,base.ES,base.BANK,base.guard=inputs,dict(ES,train=TRAIN),BANK,guard
def collect(job):
    guard()
    return base.worker(job)
def prepare():
    verify()
    BANK.mkdir(exist_ok=True)
    setup()
    if not (D/'bank.json').exists():
        hashes={}
        with ProcessPoolExecutor(12,initializer=setup) as pool:
            for name,h in pool.map(collect,[(t,i) for t,n in SIZES.items() for i in range(n)]):
                hashes[name]=h
                if len(hashes)%64==0:log(f'physics branch table {len(hashes)}/896')
        write(D/'bank.json',**hashes)
    hashes=read(D/'bank.json')
    assert len(hashes)==896
    used=set()
    for sp in ('train','ID','OOD'):
        with np.load(src.D/(sp+'.npz')) as old:used.update(map(tuple,old['q']))
    for sp in ES:
        for e in (312,313,314,315,316):
            with np.load(out(e)/(sp+'.npz')) as old:used.update(map(tuple,old['q']))
    for sp,n in SIZES.items():
        rows=[]
        for i in range(n):
            guard()
            f=base.path(sp,i)
            assert digest(f)==hashes[f.name]
            base.check(sp,i)
            with np.load(f) as b:
                assert tuple(b['q']) not in used
                if i in (0,n-1):
                    for k,v in base.sim((sp,i)).items():np.testing.assert_array_equal(b[k],v)
                rows.append({k:b[k] for k in ('q','z','y','hit','seed')}|{'ret':b['reward'].sum(1,dtype=float)})
        joined={k:np.stack([r[k] for r in rows]) for k in rows[0]}
        target=D/(sp+'.npz')
        if not target.exists():write(target,**joined)
        with np.load(target) as b:
            for k,v in joined.items():np.testing.assert_array_equal(v,b[k])
            if sp!='train':
                np.testing.assert_array_equal(b['q'][::2],b['q'][1::2])
            assert len(set(map(tuple,b['q'])))==(384 if sp=='train' else 128)
            used.update(map(tuple,b['q']))
    with np.load(D/'ID.npz') as a,np.load(D/'OOD.npz') as b:
        np.testing.assert_array_equal(a['q'][:,1:],b['q'][:,1:])
        np.testing.assert_array_equal(a['z'],b['z'])
        assert np.all(a['q'][:,0]*b['q'][:,0]>0)
        assert np.max(abs(a['q'][:,0]))<=.075<=np.min(abs(b['q'][:,0]))
    log('verified 896 training/evaluation worlds and first/last reproduction on both splits')
def assemble():
    with np.load(D/'train.npz') as b:
        data=dict(q=b['q'],hit=b['hit'],y=b['y'],lab=label(b['z']),grid=GRID/.162,methods=METHODS,manifest=digest(D/'manifest.json'))
    for field in ('q','y'):
        rows=[]
        for sp in SPLITS:
            with np.load(D/(sp+'.npz')) as b:rows.append(b[field] if field=='q' else b[field][:,4:9])
        data['eval'+field]=np.concatenate(rows)
    if not INPUT.exists():write(INPUT,**data)
    with np.load(INPUT) as b:
        for k,v in data.items():np.testing.assert_array_equal(b[k],v)
def ssh(cmd):return sub.check_output(SSH+[HOST,cmd],text=True,timeout=30).strip()
def sync(a,b):sub.run(['rsync','--timeout=60','-a','-e',' '.join(SSH),a,b],check=True,timeout=120)
def upload():
    guard()
    ssh('umask 077; mkdir -p '+REMOTE)
    for file in (GPU,INPUT):
        sync(str(file),HOST+':'+REMOTE+'/'+file.name)
        assert ssh('cd '+REMOTE+' && sha256sum '+file.name).split()[0]==digest(file)
def run(s):
    guard()
    f=dst(s)
    if f.exists():return
    h=digest(INPUT)
    if s>=87:
        args=SSH+[HOST,'cd '+REMOTE+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/newt/bin/python -Bu '+GPU.name+' '+INPUT.name+' '+f.name+' '+h+' a6000']
    else:
        args=[str(Path.home()/'miniconda3/envs/fasttd3/bin/python'),'-Bu',str(GPU),str(INPUT),str(f.resolve()),h,'v100']
    with (ROOT/'logs'/f'E317-{s}.log').open('a') as fh:
        while True:
            guard()
            v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
            if v.returncode!=75:break
            time.sleep(25)
        v.check_returncode()
    if s>=87:
        expected=ssh('cd '+REMOTE+' && sha256sum '+f.name).split()[0]
        tmp=f.with_suffix('.incoming')
        sync(HOST+':'+REMOTE+'/'+f.name,str(tmp))
        assert digest(tmp)==expected and not f.exists()
        tmp.replace(f)
    with np.load(f) as b:
        assert b['signature']==h and b['seed']==s
        log(f"s{s} {b['name']} {b['uuid']} 7 training runs and inference on both splits complete")
def dispatch():
    assemble()
    if any(not dst(s).exists() for s in SEEDS[3:]):upload()
    log('Running the seven conditions of the same seed on one card. V100 84~86, A6000 87~89')
    with ThreadPoolExecutor(6) as pool:list(pool.map(run,SEEDS))
def pipeline():
    verify()
    if not (D/'check.json').exists():
        prepare()
        dispatch()
        verify()
        from bar_branch_report import publish
        publish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:
        from length_finish import pending,publish as send
        send([e for e in read(D/'entries.json') if pending(e)])
    except Exception:traceback.print_exc()
    verify()
    from finalize import finalize
    finalize('E317','E317')
    log('results published')
if __name__=='__main__':
    if sys.argv[1]=='register':
        D.mkdir(exist_ok=True)
        assert not any(D.iterdir()) and not paused(317) and not any(f.exists() for f in paths())
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
        verify()
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
