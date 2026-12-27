"""E301 durable dispatch, exclusive V100, per-seed resumable."""
from bar_bank import *
import subprocess as sub,itertools,traceback
SEEDS=(52,53,54)
METHODS=('DPT','ASTEROID','FM','Joint','Guided','Sham')
def dst(s,m,sp):return ROOT/'raw'/f'E301-{s}-{m}-{sp}.npz'
def paths():return [dst(*j) for j in itertools.product(SEEDS,METHODS,SPLITS)]
def meta():
    files=signature()
    files.update({str(f.relative_to(REPO)):digest(f) for f in (P/'bar_job.py',P/'bar_learn.py',P/'bar_report.py',P/'shape_publish.py',D/'collection.json',D/'attempts.md')})
    return dict(experiment_id='E301',baseline='FM',comparison_suite='push_context',comparison_variable='shared_dynamics_guidance',
        methods=METHODS,seeds=SEEDS,eval_seed=ES,action_seed=2026630301,bootstrap_seed=2026640301,K=2,H=500,
        retained_history=True,trials_per_split=256,attempt=2,protocol=digest(PLAN),training_budget='1200x128, 512 worlds, 4 fits/seed',
        tags=['E301','icrl-comparison','push-context'],primary='OOD Guided minus FM success by attempt 2',threshold=.05,
        expected=len(paths()),trigger='36 verified arms and 1024 worlds',evaluation_protocol='common initial states, stop at success',
        template='paired intervals and full curves',gpu='V100',files=files)
def verify():
    guard()
    assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
    assert read(D/'collection.json')['files']==signature()
def prepare():
    if not (D/'bank.json').is_file():collect()
    hashes=read(D/'bank.json')
    assert len(hashes)==sum(LIMIT.values())
    for sp,n in LIMIT.items():
        arrays=[]
        for i in range(n):
            f=path(sp,i)
            assert digest(f)==hashes[f.name]
            check(sp,i)
            with np.load(f) as d:
                arrays.append({k:d[k] for k in ('seed','q','z','y','n','hit')}|{'ret':d['reward'].sum(1,dtype='float64')})
        joined={k:np.stack([r[k] for r in arrays]) for k in arrays[0]}
        target=D/(sp+'.npz')
        if not target.exists():write(target,**joined)
        with np.load(target) as d:
            for k,v in joined.items():np.testing.assert_array_equal(v,d[k])
    for sp in LIMIT:
        with np.load(D/(sp+'.npz')) as b:assert b['hit'].any(), 'no reachable successful contact'
    log('1024 worlds checked')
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
        with (ROOT/'logs'/f'E301-{s}.log').open('a') as f:
            p=sub.Popen([str(py),'-Bu',str(P/'bar_learn.py'),str(s)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,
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
        waiting=[s for s in SEEDS if s not in running and any(not dst(s,m,sp).exists() for m in METHODS for sp in SPLITS)]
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
        from bar_report import publish
        assert digest(P/'bar_report.py')==read(D/'report_lock.json')['sha']
        publish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:
        from length_finish import pending,publish as send
        send([e for e in read(D/'entries.json') if pending(e)])
    except Exception:traceback.print_exc()
    verify()
    from finalize import finalize
    finalize('E301','E301')
    log('results published')
if __name__=='__main__':
    if sys.argv[1]=='register':
        assert not (D/'manifest.json').exists() and not any(f.exists() for f in paths())
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
