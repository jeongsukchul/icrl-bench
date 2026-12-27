"""E312 frozen Push Bar. Preserve history, change only the next query geometry."""
import bar_matched as src
import bar_bank as base
from bar_matched import (REPO,ROOT,P,SEEDS,METHODS,FITS,GRID,read,write,digest,paused,out,label,mode,family)
import numpy as np
from pathlib import Path
import sys,os,fcntl,json,time,itertools,subprocess as sub,traceback
from concurrent.futures import ProcessPoolExecutor
D=out(312)
PLAN=REPO/'research/protocols/20261222_push_reset.md'
ES={'ID':2027170312,'OOD':2027180312}
COND={'ID':('ID','ID'),'IDtoOOD':('ID','OOD'),'OODtoID':('OOD','ID'),'OOD':('OOD','OOD')}
BANK=ROOT/'raw/E312'
def dst(s,m,sp):return ROOT/'raw'/f'E312-{s}-{m}-{sp}.npz'
def paths():return [dst(*j) for j in itertools.product(SEEDS,METHODS,COND)]
def log(msg):
    line=time.strftime('%F %T KST | E312 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    files=[PLAN,Path(__file__),P/'bar_reset_eval.py',P/'bar_reset_report.py',P/'shape_publish.py',
           src.D/'manifest.json',src.D/'check.json',src.D/'train.npz']
    files.extend(src.source(s,m,'ID') for s,m in itertools.product(SEEDS,FITS))
    return dict(experiment_id='E312',baseline='DPT',comparison_suite='push_reset',comparison_variable='history_or_query',
        methods=list(METHODS),seeds=list(SEEDS),eval_seed=ES,action_seed=2027190312,bootstrap_seed=2027200312,
        training_budget='frozen E306, zero updates',attempt=1,tags=['E312','icrl-comparison','push-reset'],primary='FMMode-DPT query minus history pp',
        threshold='replicate native and equal-bank direction, paired CI, sign per seed and order',expected=len(paths()),
        K=2,H=500,retained_history=True,trials_per_split=256,evaluation_protocol=COND,protocol=digest(PLAN),
        trigger='512 physics archives, 54 original action checks, 108 outputs',template='4 conditions, 2 attempts, paired differences',
        gpu='V100',files={str(f.relative_to(REPO)):digest(f) for f in files})
def guard():
    if paused(312):raise SystemExit(8)
def verify():
    guard()
    src.verify()
    assert digest(D/'registered.md')==digest(PLAN)
    assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
def inputs(sp,i):
    r=np.random.default_rng(ES['ID']+2*(i//2))
    lo=.25+.375*((i//2)%2)
    z=r.choice([-1,1])*r.uniform(lo,lo+.375,2)[i%2]
    u=r.uniform(-1.,1.)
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
    used=set()
    for sp in ('train','ID','OOD'):
        with np.load(src.D/(sp+'.npz')) as old:used.update(map(tuple,old['q']))
    for sp in ES:
        rows=[]
        for i in range(256):
            guard()
            f=base.path(sp,i)
            assert digest(f)==hashes[f.name]
            base.check(sp,i)
            with np.load(f) as b:
                assert tuple(b['q']) not in used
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
    log('verified 512 independent worlds and first/last reproduction on both splits')
def launch(s,idx):
    # uuid and all device locks checked twice. Never target local GPU 3.
    assert idx in [0,2,4,7,1,5,6]
    def query():
        out=sub.check_output(['nvidia-smi','-i',str(idx),'--query-gpu=uuid,name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        uuid,name,mem,util=map(str.strip,out.split(','))
        assert 'V100' in name
        pids=sub.check_output(['nvidia-smi','-i',uuid,'--query-compute-apps=pid','--format=csv,noheader'],text=True)
        return uuid,int(mem)<128 and int(util)==0 and not pids.strip()
    uuid,idle=query()
    if not idle:return
    locks=[]
    try:
        for f in [Path.home()/f'.icrl-{uuid}.lock',REPO/'runs/darkpoint_strict/logs'/f'{uuid}.lock',ROOT.parent/'logs'/f'gpu.{uuid}.lock',D/f's{s}.lock']:
            fd=f.open('a')
            locks.append(fd)
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return
        time.sleep(1)
        if query()!=(uuid,True):return
        verify()
        py=Path.home()/'miniconda3/envs/fasttd3/bin/python'
        with (ROOT/'logs'/f'E312-{s}.log').open('a') as f:
            p=sub.Popen([str(py),'-Bu',str(P/'bar_reset_eval.py'),str(s)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,
                CUBLAS_WORKSPACE_CONFIG=':4096:8'),stdout=f,stderr=sub.STDOUT,pass_fds=tuple(x.fileno() for x in locks))
        log(f'V100 {idx} {uuid} s{s} pid={p.pid}')
        return p
    finally:
        for fd in locks:fd.close()
def dispatch():
    running={}
    while True:
        guard()
        for s,p in list(running.items()):
            if p.poll() is None:continue
            assert p.returncode==0,(s,p.returncode)
            del running[s]
        waiting=[s for s in SEEDS if s not in running and any(not dst(s,m,sp).exists() for m in METHODS for sp in COND)]
        if not waiting and not running:break
        for s in waiting:
            for idx in (0,2,4,7,1,5,6):
                proc=launch(s,idx)
                if proc:
                    running[s]=proc
                    break
        time.sleep(3 if running else 25)
def pipeline():
    verify()
    if not (D/'check.json').exists():
        prepare()
        dispatch()
        verify()
        from bar_reset_report import publish
        publish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:
        from length_finish import pending,publish as send
        send([e for e in read(D/'entries.json') if pending(e)])
    except Exception:traceback.print_exc()
    verify()
    from finalize import finalize
    finalize('E312','E312')
    log('results published')
if __name__=='__main__':
    if sys.argv[1]=='register':
        D.mkdir(exist_ok=True)
        assert not any(D.iterdir()) and not paused(312) and not any(f.exists() for f in paths())
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
        verify()
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
