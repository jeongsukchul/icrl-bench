from bar_matched_bank import *
import subprocess as sub,itertools,traceback
SEEDS=(52,53,54)
METHODS=('Truth','Nearest','DPT','ASTEROID','Point','GaussianMode','FMOne','FMMean','FMMode')
FITS=('DPT','ASTEROID','Point','Gaussian','FM')
def family(m):
    if m.startswith('FM'):return 'FM'
    if m=='GaussianMode':return 'Gaussian'
    return m
def source(s,m,sp):
    if m=='Truth':return D/(sp+'.npz')
    if m=='Nearest':return D/'train.npz'
    return D/f'{family(m)}-{s}.pt'
def label(z):return np.abs(z[...,None]-GRID/.162).argmin(-1)
def mode(samples):
    votes=label(samples)
    counts=(votes[:,:,None]==np.arange(13)).sum(1)
    return np.where(counts==counts.max(1,keepdims=True),np.abs(samples.mean(1,keepdims=True)-GRID/.162),np.inf).argmin(1)
def dst(s,m,sp):return ROOT/'raw'/f'E306-{s}-{m}-{sp}.npz'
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
def meta():
    files=signature()
    fs=[P/f for f in ('bar_matched.py','bar_matched_bank.py','bar_matched_eval.py','bar_matched_eval_report.py','shape_publish.py')]
    fs += [PLAN,D/'collection.json']
    files.update({str(f.relative_to(REPO)):digest(f) for f in fs})
    return dict(experiment_id='E306',baseline='DPT',comparison_suite='push_matched',comparison_variable='decision_rule',
        methods=METHODS,seeds=SEEDS,eval_seed=ES,action_seed=2027040306,bootstrap_seed=2027050306,
        K=2,H=500,retained_history=True,trials_per_split=256,attempt=1,protocol=digest(PLAN),training_budget='384 labels, 1200x128, 5 fits/seed',
        tags=['E306','icrl-comparison','push-matched'],primary='OOD FMMode minus DPT success by attempt 2',threshold=.05,
        expected=len(paths()),trigger='54 arms, 896 worlds, 15 fits, 6 replays',evaluation_protocol='paired worlds, absorb on success',
        template='paired intervals and full curves',gpu='V100',files=files)
def verify():
    guard()
    assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
    assert read(OLD/'collection.json')['files']==signature()
def prepare():
    if not (D/'bank.json').exists():collect()
    hashes=read(D/'bank.json')
    assert len(hashes)==896
    used=set()
    for i in (301,303,304,305):
        for sp in (('train',*SPLITS) if i==301 else (*SPLITS,'C52','C53','C54') if i==305 else SPLITS):
            with np.load(out(i)/(sp+'.npz')) as b:used.update(map(tuple,b['q']))
    for sp,n in SIZES.items():
        rows=[]
        for i in range(n):
            guard()
            f=path(sp,i)
            assert digest(f)==hashes[f.name]
            check(sp,i)
            with np.load(f) as b:
                assert tuple(b['q']) not in used
                if i in (0,n-1):
                    for k,v in sim((sp,i)).items():np.testing.assert_array_equal(b[k],v)
                rows.append({k:b[k] for k in ('seed','q','z','y','n','hit')}|{'ret':b['reward'].sum(1,dtype='float64')})
        joined={k:np.stack([r[k] for r in rows]) for k in rows[0]}
        target=D/(sp+'.npz')
        if not target.exists():write(target,**joined)
        with np.load(target) as b:
            for k,v in joined.items():np.testing.assert_array_equal(v,b[k])
            assert b['hit'].any()
            geo=set(map(tuple,b['q']))
            assert len(geo)==(384 if sp=='train' else 128)
            used.update(geo)
            assert ((np.abs(b['q'][:,0])>.075)==(sp=='OOD')).all()
            if sp=='train':
                assert len(np.unique(label(b['z'])))==13
            else:
                np.testing.assert_array_equal(b['q'][::2],b['q'][1::2])
                z=b['z'].reshape(-1,2)
                assert (z[:,0]*z[:,1]>0).all()
                assert ((abs(z)>=.625)==(np.arange(128)[:,None]%2)).all()
    with np.load(D/'ID.npz') as a,np.load(D/'OOD.npz') as b:
        np.testing.assert_array_equal(a['q'][:,1:],b['q'][:,1:])
        np.testing.assert_array_equal(a['z'],b['z'])
    log('checked 384 training and 512 evaluation worlds, 6 reproductions, 13 cells')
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
        with (ROOT/'logs'/f'E306-{s}.log').open('a') as f:
            p=sub.Popen([str(py),'-Bu',str(P/'bar_matched_eval.py'),str(s)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,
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
        from bar_matched_eval_report import publish
        publish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:
        from length_finish import pending,publish as send
        send([e for e in read(D/'entries.json') if pending(e)])
    except Exception:traceback.print_exc()
    verify()
    from finalize import finalize
    finalize('E306','E306')
    log('results published')
if __name__=='__main__':
    if sys.argv[1]=='register':
        assert not (D/'manifest.json').exists() and not any(f.exists() for f in paths())
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
