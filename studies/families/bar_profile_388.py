"""Group variance in controlled Push Bar."""
import bar_exposure_387 as parent
import bar_commands as prev
import bar_guided_385 as source
import bar_matched as src
import bar_bank as base
from bar_matched import (REPO,ROOT,P,SEEDS,METHODS,FITS,GRID,read,write,digest,paused,out,label,mode,family)
import numpy as np
from pathlib import Path
import sys,os,fcntl,json,time,itertools,subprocess as sub,traceback
from concurrent.futures import ProcessPoolExecutor
D=out(388)
PLAN=REPO/'research/protocols/20261224_push_profile.md'
ES={'ID':2042400388,'OOD':2042410388}
SPLITS=tuple(ES)
from fixed_sync import SSH,HOST
from concurrent.futures import ThreadPoolExecutor
SEEDS=(90,91,92,93,94,95)
METHODS=prev.METHODS+('Fixed40','Point','FM','Guided','FixedUnit','FixedMedian','GaussianVote','ConstantVote','Exact','GaussianMean','RandomKeep','SeenOnly','GlobalProfile','FailureProfile','VisibilityProfile')
GPU=P/'profile_gpu_388.py'
REMOTE='icrl_push_388'
INPUT=D/'input.npz'
BANK=ROOT/'raw/E388'
def dst(s):return ROOT/'raw'/f'E388-{s}.npz'
FIT=D/'fit.npz'
def trained(s):return ROOT/'raw'/f'E388-{s}-fit.npz'
def paths():return [f(s) for f in (trained,dst) for s in SEEDS]
def log(msg):
    line=time.strftime('%F %T KST | E388 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    files=[PLAN,Path(__file__),GPU,P/'profile_report_388.py',P/'shape_publish.py',P/'fixed_sync.py',
           P/'bar_bank.py',P/'bar_matched.py',src.D/'manifest.json',src.D/'train.npz',src.D/'bank.json',P/'bar_matched_bank.py',P/'bar_commands.py',prev.D/'manifest.json',prev.D/'check.json',prev.INPUT,*prev.paths()]
    files.extend([P/'bar_guided_385.py',P/'guided_gpu_385.py',P/'guided_report_385.py',source.D/'manifest.json',source.D/'check.json',source.FIT,*source.paths()])
    files.extend([base.MW/'metaworld'/k for k in ('sawyer_xyz_env.py','envs/sawyer_push_test_v2.py','policies/sawyer_push_test_v2_policy.py')])
    files.extend([P/'bar_exposure_387.py',P/'exposure_gpu_387.py',P/'exposure_report_387.py',
                  parent.D/'manifest.json',parent.D/'check.json',parent.FIT,*parent.paths()])
    return dict(experiment_id='E388',baseline='DPT',comparison_suite='push_profile',comparison_variable='loss_profile',
        methods=list(METHODS),seeds=list(SEEDS),eval_seed=ES,bootstrap_seed=2042420388,seed_sensitivity=2042430388,
        training_budget='E306 384 worlds, 3x1200x128 per seed, frozen E363/E385/E386/E387',attempt=1,tags=['E388','icrl-comparison','push-profile'],
        primary='VisibilityProfile minus GaussianMean 2pp noninferiority both splits and OOD vs GlobalProfile',
        threshold='both NI lower > -2pp and OOD mean>=3pp lower>0 vs GlobalProfile',expected=len(paths()),K=2,H=500,retained_history=True,trials_per_split=1024,evaluation_protocol=SPLITS,protocol=digest(PLAN),
        trigger='2048 physical worlds, 12 seed archives, 42 frozen direct models, 132 eval and 18 train jobs',template='paired complete adaptation curves',
        gpu='V100 90-93, A6000 94-95',files={str(f.relative_to(REPO)):digest(f) for f in files})
def guard():
    if paused(388):raise SystemExit(8)
def verify():
    guard()
    parent.verify()
    assert read(parent.D/"check.json")["sha256"]=={f.name:digest(f) for f in parent.paths()}
    assert read(source.D/'check.json')['sha256']=={f.name:digest(f) for f in source.paths()}
    assert read(prev.D/'check.json')['sha256']=={f.name:digest(f) for f in prev.paths()}
    assert digest(D/'registered.md')==digest(PLAN)
    assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
def inputs(sp,i):
    r=np.random.default_rng(ES['ID']+4*(i//4))
    lo=.25+.375*((i//4)%2)
    z=r.choice([-1,1])*r.uniform(lo,lo+.375,4)[i%4]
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
        with ProcessPoolExecutor(24,initializer=setup) as pool:
            for name,h in pool.map(collect,itertools.product(ES,range(1024))):
                hashes[name]=h
                if len(hashes)%64==0:log(f'physics branch table {len(hashes)}/2048')
        write(D/'bank.json',**hashes)
    hashes=read(D/'bank.json')
    assert len(hashes)==2048
    used=set(); known=set()
    for sp in ('train','ID','OOD'):
        with np.load(src.D/(sp+'.npz')) as old:used.update(map(tuple,old['q'])); known.update(old['z'])
    for sp in ES:
        for e in (*range(312,321),363,364,365,385,386,387):
            with np.load(out(e)/(sp+'.npz')) as old:used.update(map(tuple,old['q'])); known.update(old['z'])
    for sp in ES:
        rows=[]
        for i in range(1024):
            guard()
            f=base.path(sp,i)
            assert digest(f)==hashes[f.name]
            base.check(sp,i)
            with np.load(f) as b:
                assert tuple(b['q']) not in used and b['z'].item() not in known
                if i in (0,1023):
                    for k,v in base.sim((sp,i)).items():np.testing.assert_array_equal(b[k],v)
                rows.append({k:b[k] for k in ('q','z','y','hit','seed')}|{'ret':b['reward'].sum(1,dtype=float)})
        joined={k:np.stack([r[k] for r in rows]) for k in rows[0]}
        target=D/(sp+'.npz')
        if not target.exists():write(target,**joined)
        with np.load(target) as b:
            for k,v in joined.items():np.testing.assert_array_equal(v,b[k])
            np.testing.assert_array_equal(b['q'],np.repeat(b['q'][::4],4,axis=0))
            assert len(set(map(tuple,b['q'])))==256
            used.update(map(tuple,b['q']))
    with np.load(D/'ID.npz') as a,np.load(D/'OOD.npz') as b:
        np.testing.assert_array_equal(a['q'][:,1:],b['q'][:,1:])
        np.testing.assert_array_equal(a['z'],b['z'])
        assert np.all(a['q'][:,0]*b['q'][:,0]>0)
        assert np.max(abs(a['q'][:,0]))<=.075<=np.min(abs(b['q'][:,0]))
    log('verified 2048 paired worlds and first/last reproduction on both splits')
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
    data=dict(methods=prev.METHODS,manifest=digest(D/'manifest.json'))
    raw=feedback('train',384)
    with np.load(prev.INPUT) as b:
        failed=raw[~b['hit'][:,6]]
        mu=failed.mean(0)
        sd=failed.std(0).clip(.001)
        np.testing.assert_array_equal(b['y'][:,6,4:],(raw-mu)/sd)
        data.update(refq=b['evalq'],refy=b['evaly'][:,0])
    q=[];y=[]
    for sp in SPLITS:
        trace=feedback(sp,1024)
        with np.load(D/(sp+'.npz')) as b:
            q.append(b['q'])
            y.append(np.c_[b['y'][:,6],(trace-mu)/sd])
    data.update(evalq=np.concatenate(q),evaly=np.concatenate(y))
    assert np.isfinite(data['evaly']).all()
    for s in SEEDS:
        with np.load(prev.dst(s)) as b:
            assert b['seed']==s and b['signature']==digest(prev.INPUT)
            for m in prev.METHODS:
                key=f'{s}_{m}_'
                prefix=m+'_param_'
                data.update({key+k[len(prefix):]:b[k] for k in b.files if k.startswith(prefix)})
                data[key+'ref']=b[m+'_logits'][0]
    data.update({f'train{s}':digest(trained(s)) for s in SEEDS})
    if not INPUT.exists():write(INPUT,**data)
    with np.load(INPUT) as b:
        for k,v in data.items():np.testing.assert_array_equal(b[k],v)
def ssh(cmd):return sub.check_output(SSH+[HOST,cmd],text=True,timeout=30).strip()
def sync(a,b):sub.run(['rsync','--timeout=60','-a','-e',' '.join(SSH),a,b],check=True,timeout=120)
def upload(bank):
    guard()
    ssh('umask 077; mkdir -p '+REMOTE)
    for file in (GPU,bank):
        sync(str(file),HOST+':'+REMOTE+'/'+file.name)
        assert ssh('cd '+REMOTE+' && sha256sum '+file.name).split()[0]==digest(file)
def run(s,bank):
    guard()
    f=trained(s) if bank==FIT else dst(s)
    if f.exists():return
    h=digest(bank)
    if s>=94:
        args=SSH+[HOST,'cd '+REMOTE+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/newt/bin/python -Bu '+GPU.name+' '+bank.name+' '+f.name+' '+h+' a6000']
    else:
        args=[str(Path.home()/'miniconda3/envs/fasttd3/bin/python'),'-Bu',str(GPU),str(bank),str(f.resolve()),h,'v100']
    with (ROOT/'logs'/f'E388-{s}.log').open('a') as fh:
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
        log(f"s{s} {b['name']} {b['uuid']} {bank.name} complete")
def dispatch(bank):
    output=trained if bank==FIT else dst
    if any(not output(s).exists() for s in SEEDS[4:]):upload(bank)
    with ThreadPoolExecutor(6) as pool:list(pool.map(lambda s:run(s,bank),SEEDS))
def training():
    with np.load(prev.INPUT) as b,np.load(src.D/'train.npz') as a:
        for k in ('q','hit'):np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(a['y'],b['y'][...,:4])
        data=dict(q=b['q'],y=b['y'][:,6],failed=~b['hit'][:,6],z=a['z'],manifest=digest(D/'manifest.json'))
    for s in SEEDS:
        with np.load(parent.trained(s)) as b:
            assert b['signature']==digest(parent.FIT) and b['seed']==s
            data.update({str(s)+'_'+k:b[k] for k in b.files})
    if not FIT.exists():write(FIT,**data)
    with np.load(FIT) as f:
        for k,v in data.items():np.testing.assert_array_equal(v,f[k])
    dispatch(FIT)
def pipeline():
    verify()
    if not (D/'check.json').exists():
        # Fork the simulator workers in a separate process, independent of GPU scheduling.
        proc=sub.Popen([sys.executable,'-Bu',__file__,'physics'])
        try:training()
        finally:code=proc.wait()
        assert code==0
        assemble()
        dispatch(INPUT)
        verify()
        from profile_report_388 import publish
        publish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:
        from length_finish import pending,publish as send
        send([e for e in read(D/'entries.json') if pending(e)])
    except Exception:traceback.print_exc()
    verify()
    from finalize import finalize
    finalize('E388','E388')
    log('results published')
if __name__=='__main__':
    if sys.argv[1]=='register':
        D.mkdir(exist_ok=True)
        assert not any(D.iterdir()) and not paused(388) and not any(f.exists() for f in paths())
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
        verify()
    elif sys.argv[1]=='physics':prepare()
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
