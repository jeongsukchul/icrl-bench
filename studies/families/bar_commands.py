"""Own-command feedback in controlled Push Bar."""
import bar_matched as src
import bar_bank as base
from bar_matched import (REPO,ROOT,P,SEEDS,METHODS,FITS,GRID,read,write,digest,paused,out,label,mode,family)
import numpy as np
from pathlib import Path
import sys,os,fcntl,json,time,itertools,subprocess as sub,traceback
from concurrent.futures import ProcessPoolExecutor
D=out(363)
PLAN=REPO/'research/protocols/20261222_push_commands.md'
ES={'ID':2027700363,'OOD':2027710363}
SPLITS=tuple(ES)
from fixed_sync import SSH,HOST
from concurrent.futures import ThreadPoolExecutor
SEEDS=(90,91,92,93,94,95)
METHODS=('ASTEROID','DPT','DPTMask','DPTTime','DPTCmd','DPTMaskTime','DPTMaskCmd')
GPU=P/'bar_commands_gpu.py'
REMOTE='icrl_push_363'
INPUT=D/'input.npz'
BANK=ROOT/'raw/E363'
def dst(s):return ROOT/'raw'/f'E363-{s}.npz'
def paths():return [dst(s) for s in SEEDS]
def log(msg):
    line=time.strftime('%F %T KST | E363 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    files=[PLAN,Path(__file__),GPU,P/'bar_commands_report.py',P/'shape_publish.py',P/'fixed_sync.py',
           P/'bar_bank.py',P/'bar_matched.py',src.D/'manifest.json',src.D/'train.npz',src.D/'bank.json',P/'bar_matched_bank.py']
    return dict(experiment_id='E363',baseline='ASTEROID',comparison_suite='push_commands',comparison_variable='command_history',
        methods=list(METHODS),seeds=list(SEEDS),eval_seed=ES,bootstrap_seed=2027720363,
        training_budget='384 labels, 1200x128, 42 fits',attempt=1,tags=['E363','icrl-comparison','push-commands'],
        primary='OOD 2-attempt success pp DPTMaskCmd minus DPTMaskTime',
        threshold='mean>=5pp lower>0, vs DPTMask also >=5pp lower>0, both device groups and ID positive. upper<5 rejects 5pp',
        expected=len(paths()),K=2,H=500,retained_history=True,trials_per_split=256,evaluation_protocol=SPLITS,protocol=digest(PLAN),
        trigger='512 physical worlds, 6 seed archives, 42 fits and 84 eval arms',template='paired complete adaptation curves',
        gpu='V100 90-93, A6000 94-95',files={str(f.relative_to(REPO)):digest(f) for f in files})
def guard():
    if paused(363):raise SystemExit(8)
def verify():
    guard()
    src.verify()
    assert digest(D/'registered.md')==digest(PLAN)
    assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
def inputs(sp,i):
    r=np.random.default_rng(ES['ID']+2*(i//2))
    lo=.25+.375*((i//2)%2)
    z=r.choice([-1,1])*r.uniform(lo,lo+.375,2)[i%2]
    u=r.uniform(-1,1)
    x=.075*u if sp=='ID' else np.sign(u)*(.075+.025*abs(u))
    return z,np.array([x,r.uniform(.60,.70),r.uniform(-.1,.1)])
def setup():
    base.inputs,base.ES,base.BANK,base.guard=inputs,ES,BANK,guard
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
            for name,h in pool.map(collect,itertools.product(ES,range(256))):
                hashes[name]=h
                if len(hashes)%64==0:log(f'physics branch table {len(hashes)}/512')
        write(D/'bank.json',**hashes)
    hashes=read(D/'bank.json')
    assert len(hashes)==512
    used=set(); known=set()
    for sp in ('train','ID','OOD'):
        with np.load(src.D/(sp+'.npz')) as old:used.update(map(tuple,old['q'])); known.update(old['z'])
    for sp in ES:
        for e in range(312,321):
            with np.load(out(e)/(sp+'.npz')) as old:used.update(map(tuple,old['q'])); known.update(old['z'])
    for sp in ES:
        rows=[]
        for i in range(256):
            guard()
            f=base.path(sp,i)
            assert digest(f)==hashes[f.name]
            base.check(sp,i)
            with np.load(f) as b:
                assert tuple(b['q']) not in used and b['z'].item() not in known
                if i in (0,255):
                    for k,v in base.sim((sp,i)).items():np.testing.assert_array_equal(b[k],v)
                rows.append({k:b[k] for k in ('q','z','y','hit','seed')}|{'ret':b['reward'].sum(1,dtype=float)})
        joined={k:np.stack([r[k] for r in rows]) for k in rows[0]}
        target=D/(sp+'.npz')
        if not target.exists():write(target,**joined)
        with np.load(target) as b:
            for k,v in joined.items():np.testing.assert_array_equal(v,b[k])
            np.testing.assert_array_equal(b['q'][::2],b['q'][1::2])
            assert len(set(map(tuple,b['q'])))==128
            used.update(map(tuple,b['q']))
    with np.load(D/'ID.npz') as a,np.load(D/'OOD.npz') as b:
        np.testing.assert_array_equal(a['q'][:,1:],b['q'][:,1:])
        np.testing.assert_array_equal(a['z'],b['z'])
        assert np.all(a['q'][:,0]*b['q'][:,0]>0)
        assert np.max(abs(a['q'][:,0]))<=.075<=np.min(abs(b['q'][:,0]))
    log('verified 512 paired worlds and first/last reproduction on both splits')
def feedback(sp,n):
    folder=src.BANK if sp=='train' else BANK
    hashes=read((src.D if sp=='train' else D)/'bank.json')
    rows=[]
    for i in range(n):
        file=folder/f'{sp}-{i:04d}.npz'
        assert digest(file)==hashes[file.name]
        with np.load(file) as d:
            a=d['action'][6,:int(d['n'][6]),:3].astype(float)
            assert len(a)>=2 and np.isfinite(a).all()
            t=np.argmax(np.diff(a[:,1]))+1
            cmd=a[np.minimum(t+np.arange(0,36,2),len(a)-1)]-a[t]
            rows.append(np.r_[t,len(a),cmd.T.ravel()])
    return np.stack(rows)
def assemble():
    with np.load(src.D/'train.npz') as b:
        data=dict(q=b['q'],hit=b['hit'],y=b['y'],lab=label(b['z']),grid=GRID/.162,methods=METHODS,manifest=digest(D/'manifest.json'))
    for field in ('q','y'):
        rows=[]
        for sp in SPLITS:
            with np.load(D/(sp+'.npz')) as b:rows.append(b[field] if field=='q' else b[field][:,6:7])
        data['eval'+field]=np.concatenate(rows)
    raw=feedback('train',384)
    failed=raw[~data['hit'][:,6]]
    mu=failed.mean(0)
    sd=failed.std(0).clip(.001)
    train=np.zeros((384,13,56))
    train[:,6]=(raw-mu)/sd
    test=(np.concatenate([feedback(sp,256) for sp in SPLITS])-mu)/sd
    data['y']=np.concatenate([data['y'],train],-1)
    data['evaly']=np.concatenate([data['evaly'],test[:,None]],-1)
    assert np.isfinite(data['evaly']).all()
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
    if s>=94:
        args=SSH+[HOST,'cd '+REMOTE+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/newt/bin/python -Bu '+GPU.name+' '+INPUT.name+' '+f.name+' '+h+' a6000']
    else:
        args=[str(Path.home()/'miniconda3/envs/fasttd3/bin/python'),'-Bu',str(GPU),str(INPUT),str(f.resolve()),h,'v100']
    with (ROOT/'logs'/f'E363-{s}.log').open('a') as fh:
        while True:
            guard()
            v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
            if v.returncode!=75:break
            time.sleep(25)
        v.check_returncode()
    if s>=94:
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
    if any(not dst(s).exists() for s in SEEDS[4:]):upload()
    log('Running the seven conditions of the same seed on one card. V100 90~93, A6000 94~95')
    with ThreadPoolExecutor(6) as pool:list(pool.map(run,SEEDS))
def pipeline():
    verify()
    if not (D/'check.json').exists():
        prepare()
        dispatch()
        verify()
        from bar_commands_report import publish
        publish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:
        from length_finish import pending,publish as send
        send([e for e in read(D/'entries.json') if pending(e)])
    except Exception:traceback.print_exc()
    verify()
    from finalize import finalize
    finalize('E363','E363')
    log('results published')
if __name__=='__main__':
    if sys.argv[1]=='register':
        D.mkdir(exist_ok=True)
        assert not any(D.iterdir()) and not paused(363) and not any(f.exists() for f in paths())
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
        verify()
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
