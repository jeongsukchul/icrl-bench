"""Frequency-matched first contact assignment in controlled Push Bar."""
import bar_matched as src
import bar_bank as base
from bar_matched import (REPO,ROOT,P,SEEDS,METHODS,FITS,GRID,read,write,digest,paused,out,label,mode,family)
import numpy as np
from pathlib import Path
import sys,os,fcntl,json,time,itertools,subprocess as sub,traceback
from concurrent.futures import ProcessPoolExecutor
D=out(319)
PLAN=REPO/'research/protocols/20261222_push_assign.md'
ES={'ID':2027420319,'OOD':2027430319}
SPLITS=tuple(ES)
SIZES={'ID':256,'OOD':256}
DONORS=('DPTFirst','ASTEROIDFirst','Learn')
CONDITIONS=DONORS+tuple(c+'Matched' for c in DONORS)+('Fixed','Own')
from fixed_sync import SSH,HOST
from concurrent.futures import ThreadPoolExecutor
SEEDS=(84,85,86,87,88,89)
METHODS=('ASTEROID','DPT','DPTMask','ASTEROIDMask','Self','Near','Far')
GPU=P/'bar_assign_gpu.py'
REMOTE='icrl_push_319'
INPUT=D/'input.npz'
TRAIN=D/'development.npz'
BANK=ROOT/'raw/E319'
def dst(s):return ROOT/'raw'/f'E319-{s}.npz'
def fitfile(s):return ROOT/'raw'/f'E319-{s}-fit.npz'
def paths():return [f(s) for f in (dst,fitfile) for s in SEEDS]
def log(msg):
    line=time.strftime('%F %T KST | E319 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    files=[out(318)/'ID.npz',out(318)/'bank.json',PLAN,Path(__file__),GPU,P/'bar_assign_report.py',P/'shape_publish.py',P/'fixed_sync.py',
           P/'bar_bank.py',P/'bar_matched.py',src.D/'manifest.json',src.D/'train.npz']
    for e in (316,317):
        files.extend([out(e)/'check.json',out(e)/'input.npz'])
        for s in SEEDS:
            f=source(e,s)
            assert digest(f)==read(out(e)/'check.json')['sha256'][f.name]
            files.append(f)
    return dict(experiment_id='E319',baseline='LearnMatched',comparison_suite='push_assign',comparison_variable='assignment',
        methods=list(METHODS),seeds=list(SEEDS),eval_seed=ES,bootstrap_seed=2027440319,
        training_budget='42 selectors 400 x 128 on E318 ID, frozen E316 and E317',attempt=1,tags=['E319','icrl-comparison','push-assign'],
        primary='OOD Learn-LearnMatched with DPTMask, pp',
        threshold='variation >=4 seeds, mean>=5pp positive lower, ID and OOD vs Fixed positive, upper<5 rejects',
        expected=12,K=2,H=500,retained_history=True,trials_per_split=256,evaluation_protocol=CONDITIONS,protocol=digest(PLAN),
        trigger='512 physical worlds, 12 archives, 672 eval arms',template='paired complete adaptation curves',
        gpu='V100 84-86, A6000 87-89',files={str(f.relative_to(REPO)):digest(f) for f in files})
def source(e,s):
    return ROOT/'raw'/f'E{e}-{s-6 if e==316 else s}.npz'
def guard():
    if paused(319):raise SystemExit(8)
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
            for name,h in pool.map(collect,[(t,i) for t,n in SIZES.items() for i in range(n)]):
                hashes[name]=h
                if len(hashes)%64==0:log(f'physics branch table {len(hashes)}/512')
        write(D/'bank.json',**hashes)
    hashes=read(D/'bank.json')
    assert len(hashes)==512
    used=set()
    for sp in ('train','ID','OOD'):
        with np.load(src.D/(sp+'.npz')) as old:used.update(map(tuple,old['q']))
    with np.load(out(317)/'train.npz') as old:used.update(map(tuple,old['q']))
    for sp in ES:
        for e in (312,313,314,315,316,317,318):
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
    log('verified 512 evaluation worlds and first/last reproduction on both splits')
def assemble(fit):
    target=TRAIN if fit else INPUT
    data=dict(grid=GRID/.162,methods=METHODS,manifest=digest(D/'manifest.json'))
    if fit:
        with np.load(out(318)/'ID.npz') as b:
            data['hit']=b['hit']
            hashes=read(out(318)/'bank.json')
            for i in range(256):
                f=ROOT/'raw/E318'/f'ID-{i:04d}.npz'
                assert hashes[f.name]==digest(f)
                with np.load(f) as a:
                    for k in ('q','y','hit'):np.testing.assert_array_equal(a[k],b[k][i])
    else:
        for s in SEEDS:
            with np.load(fitfile(s)) as f:
                assert f['signature']==digest(TRAIN)
                for k in f.files:
                    if '_net_' in k:data['fit_'+str(s)+'_'+k]=f[k]
    for field in ('q','y'):
        rows=[]
        for sp in (('ID',) if fit else SPLITS):
            with np.load((out(318) if fit else D)/(sp+'.npz')) as b:rows.append(b[field])
        data['eval'+field]=np.concatenate(rows)
    for e in (316,317):
        with np.load(out(e)/'input.npz') as b:
            data[f'q{e}']=b['evalq']
            data[f'y{e}']=b['evaly'][:,e-315]
        for s in SEEDS:
            with np.load(source(e,s)) as b:
                assert b['signature']==digest(out(e)/'input.npz')
                for m in (('DPT','ASTEROID') if e==316 else METHODS):
                    key=f'{e}_{s}_{m}_'
                    data[key+'ref']=b[m+'_logits'][e-315]
                    for k in b.files:
                        if k.startswith(m+'_param_'):data[key+k[len(m)+7:]]=b[k]
    if not target.exists():write(target,**data)
    with np.load(target) as b:
        for k,v in data.items():np.testing.assert_array_equal(b[k],v)
def ssh(cmd):return sub.check_output(SSH+[HOST,cmd],text=True,timeout=30).strip()
def sync(a,b):sub.run(['rsync','--timeout=60','-a','-e',' '.join(SSH),a,b],check=True,timeout=120)
def upload(payload):
    guard()
    ssh('umask 077; mkdir -p '+REMOTE)
    for file in (GPU,payload):
        sync(str(file),HOST+':'+REMOTE+'/'+file.name)
        assert ssh('cd '+REMOTE+' && sha256sum '+file.name).split()[0]==digest(file)
def run(s,fit):
    payload=TRAIN if fit else INPUT
    guard()
    f=fitfile(s) if fit else dst(s)
    if f.exists():return
    h=digest(payload)
    if s>=87:
        args=SSH+[HOST,'cd '+REMOTE+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/newt/bin/python -Bu '+GPU.name+' '+payload.name+' '+f.name+' '+h+' a6000']
    else:
        args=[str(Path.home()/'miniconda3/envs/fasttd3/bin/python'),'-Bu',str(GPU),str(payload),str(f.resolve()),h,'v100']
    with (ROOT/'logs'/f'E319-{s}.log').open('a') as fh:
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
        log(f"s{s} {b['name']} {b['uuid']} {payload.name} complete")
def dispatch(fit):
    assemble(fit)
    target=fitfile if fit else dst
    if any(not target(s).exists() for s in SEEDS[3:]):upload(TRAIN if fit else INPUT)
    log(f'{"training" if fit else "evaluation"} V100 84~86, A6000 87~89')
    with ThreadPoolExecutor(6) as pool:list(pool.map(lambda s:run(s,fit),SEEDS))
def pipeline():
    verify()
    if not (D/'check.json').exists():
        # Start a fresh interpreter for the simulator pool; never fork a running CUDA process.
        with sub.Popen([sys.executable,'-Bu',__file__,'physics']) as sim:
            dispatch(True)
            if sim.wait():raise RuntimeError('physics failed')
        dispatch(False)
        verify()
        from bar_assign_report import publish
        publish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:
        from length_finish import pending,publish as send
        send([e for e in read(D/'entries.json') if pending(e)])
    except Exception:traceback.print_exc()
    verify()
    from finalize import finalize
    finalize('E319','E319')
    log('results published')
if __name__=='__main__':
    if sys.argv[1]=='register':
        D.mkdir(exist_ok=True)
        assert not any(D.iterdir()) and not paused(319) and not any(f.exists() for f in paths())
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
        verify()
    elif sys.argv[1]=='physics':prepare()
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
