from bar_range_bank import *
import subprocess as sub,itertools,traceback
SEEDS=(52,53,54)
METHODS=('DPT','ASTEROID','FM','Joint','Guided','TruthRand','Truth','NarrowRand','Narrow','WideRand','Wide')
def dst(s,m,sp):return ROOT/'raw'/f'E305-{s}-{m}-{sp}.npz'
def paths():return [dst(*j) for j in itertools.product(SEEDS,METHODS,SPLITS)]
def dist(a):
    p=np.eye(13)[a]
    p[a<0]=0
    return p
def randomize(p):
    second=p[:,1].sum(1)>0
    ix=np.arange(len(p))^1
    both=second&second[ix]
    ans=p.copy()
    ans[both,1]=(p[both,1]+p[ix[both],1])/2
    return ans
def lookup(y,ref,wide):
    inds=np.arange(64 if wide else 0,320 if wide else 256)
    delta=(y[:,None]-ref['y'][inds][None])/[.2,.2,1,1]
    return ref['z'][inds[(delta**2).sum(2).argmin(1)]]
def meta():
    files=signature()
    fs=[P/f for f in ('bar_range.py','bar_range_bank.py','bar_range_eval.py','bar_range_eval_report.py','shape_publish.py')]
    fs+=[out(i)/(t+'.npz') for i in (303,304) for t in SPLITS]
    fs+=[PLAN,D/'collection.json',OLD/'manifest.json',OLD/'train.npz',OLD/'ID.npz',OLD/'OOD.npz']
    fs+=[OLD/f'{m}-{s}.pt' for m,s in itertools.product(METHODS[:4],SEEDS)]
    files.update({str(f.relative_to(REPO)):digest(f) for f in fs})
    return dict(experiment_id='E305',baseline='WideRand',comparison_suite='push_range',comparison_variable='response_assignment',
        methods=METHODS,seeds=SEEDS,eval_seed=ES,action_seed=2026930305,bootstrap_seed=2026950305,
        K=2,H=500,retained_history=True,trials_per_split=256,attempt=1,protocol=digest(PLAN),training_budget='frozen E301 attempt 2, no updates',
        tags=['E305','icrl-comparison','push-range'],primary='OOD pair Wide minus WideRand success by attempt 2',threshold=.05,
        expected=len(paths()),trigger='66 arms, 512 worlds, 960 calibration entries, 10 replays',evaluation_protocol='paired worlds, absorb on success',
        template='paired intervals and full curves',gpu='V100',files=files)
def verify():
    guard()
    assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
    assert read(OLD/'collection.json')['files']==signature()
def prepare():
    if not (D/'bank.json').exists():collect()
    hashes=read(D/'bank.json')
    assert len(hashes)==1472
    keys=set()
    seeds=set()
    def unique(q,z,seed):
        key=(*q,float(z))
        assert key not in keys and int(seed) not in seeds
        keys.add(key)
        seeds.add(int(seed))
    for sp in ('train',*SPLITS):
        with np.load(OLD/(sp+'.npz')) as b:
            for row in zip(b['q'],b['z'],b['seed']):unique(*row)
    for prev in (303,304):
        for sp in SPLITS:
            with np.load(out(prev)/(sp+'.npz')) as b:
                for row in zip(b['q'],b['z'],b['seed']):unique(*row)
    oldq={x[:3] for x in keys}
    for sp in CAL:
        rows=[]
        for i in range(320):
            guard()
            f=path(sp,i)
            assert digest(f)==hashes[f.name]
            check_ref(sp,i)
            with np.load(f) as b:
                unique(b['q'],b['z'],b['seed'])
                if i in (0,256):
                    for k,v in central((sp,i)).items():np.testing.assert_array_equal(b[k],v)
                rows.append({k:b[k] for k in ('seed','q','z','y')})
        joined={k:np.stack([r[k] for r in rows]) for k in rows[0]}
        target=D/(sp+'.npz')
        if not target.exists():write(target,**joined)
        with np.load(target) as b:
            for k,v in joined.items():np.testing.assert_array_equal(v,b[k])
            np.testing.assert_array_equal(b['q'][:64],b['q'][256:])
            assert (abs(b['z'][:256])<.75).all() and (abs(b['z'][256:])>=.75).all()
            np.testing.assert_array_equal(np.sign(b['z'][:64]),np.sign(b['z'][256:]))
            geometry=set(map(tuple,b['q']))
            assert len(geometry)==256 and not geometry&oldq
            oldq.update(geometry)
    for sp in SPLITS:
        rows=[]
        for i in range(256):
            guard()
            f=path(sp,i)
            assert digest(f)==hashes[f.name]
            check(sp,i)
            with np.load(f) as b:
                unique(b['q'],b['z'],b['seed'])
                if i in (0,255):
                    for k,v in sim((sp,i)).items():np.testing.assert_array_equal(b[k],v)
                rows.append({k:b[k] for k in ('seed','q','z','y','n','hit')}|{'ret':b['reward'].sum(1,dtype='float64')})
        joined={k:np.stack([r[k] for r in rows]) for k in rows[0]}
        target=D/(sp+'.npz')
        if not target.exists():write(target,**joined)
        with np.load(target) as b:
            for k,v in joined.items():np.testing.assert_array_equal(v,b[k])
            assert b['hit'].any()
            np.testing.assert_array_equal(b['q'][::2],b['q'][1::2])
            assert (np.sign(b['z'][::2])==np.sign(b['z'][1::2])).all()
            np.testing.assert_allclose(abs(b['z'][1::2])-abs(b['z'][::2]),.21)
            assert np.all((np.abs(b['z'])>=.75)==(sp=='OOD'))
            assert not set(map(tuple,b['q']))&oldq
            assert len(set(map(tuple,b['q'])))==128
    with np.load(D/'ID.npz') as a,np.load(D/'OOD.npz') as b:
        np.testing.assert_array_equal(a['q'],b['q'])
        np.testing.assert_array_equal(np.sign(a['z']),np.sign(b['z']))
    assert len(keys)==3520
    log('verified 512 evaluation worlds and 960 references; 10 reproductions complete')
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
        with (ROOT/'logs'/f'E305-{s}.log').open('a') as f:
            p=sub.Popen([str(py),'-Bu',str(P/'bar_range_eval.py'),str(s)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,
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
        from bar_range_eval_report import publish
        publish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:
        from length_finish import pending,publish as send
        send([e for e in read(D/'entries.json') if pending(e)])
    except Exception:traceback.print_exc()
    verify()
    from finalize import finalize
    finalize('E305','E305')
    log('results published')
if __name__=='__main__':
    if sys.argv[1]=='register':
        assert not (D/'manifest.json').exists() and not any(f.exists() for f in paths())
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
