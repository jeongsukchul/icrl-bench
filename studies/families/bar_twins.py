from bar_twins_bank import *
import subprocess as sub,itertools,traceback
SEEDS=(52,53,54)
METHODS=('DPT','ASTEROID','FM','Joint','Outward','Swap','RandomTarget','Guided')
def dst(s,m,sp):return ROOT/'raw'/f'E304-{s}-{m}-{sp}.npz'
def paths():return [dst(*j) for j in itertools.product(SEEDS,METHODS,SPLITS)]
def dist(a,m):
    p=np.eye(13)[a]
    if m=='Outward':
        bins=np.arange(13)
        outward=np.eye(13)[np.clip(bins+np.sign(bins-6),0,12)]
        outward[6]=(np.eye(13)[5]+np.eye(13)[7])/2
        p[:,1]=outward[a[:,1]]
    p[a<0]=0
    return p
def direction(hit):
    left=hit[:,:6].any(1)&~hit[:,6:].any(1)
    right=hit[:,7:].any(1)&~hit[:,:7].any(1)
    side=right.astype(int)-left.astype(int)
    eligible=side[::2]*side[1::2]==-1
    return side,eligible
def meta():
    files=signature()
    fs=[P/f for f in ('bar_twins.py','bar_twins_bank.py','bar_twins_eval.py','bar_twins_eval_report.py','shape_publish.py')]
    fs+=[out(303)/(t+'.npz') for t in SPLITS]
    fs+=[PLAN,D/'collection.json',OLD/'manifest.json',OLD/'train.npz',OLD/'ID.npz',OLD/'OOD.npz']
    fs+=[OLD/f'{m}-{s}.pt' for m,s in itertools.product(METHODS[:4],SEEDS)]
    files.update({str(f.relative_to(REPO)):digest(f) for f in fs})
    return dict(experiment_id='E304',baseline='RandomTarget',comparison_suite='push_twins',comparison_variable='gradient_target',
        methods=METHODS,seeds=SEEDS,eval_seed=ES,action_seed=2026830304,bootstrap_seed=2026840304,
        K=2,H=500,retained_history=True,trials_per_split=256,attempt=1,protocol=digest(PLAN),training_budget='frozen E301 attempt 2, no updates',
        tags=['E304','icrl-comparison','push-twins'],primary='opposite pairs 50:50 Guided minus RandomTarget success by attempt 2',threshold=.05,
        expected=len(paths()),trigger='48 verified arms, 512 worlds and 4 replays',evaluation_protocol='paired worlds, absorb on success',
        template='paired intervals and full curves',gpu='V100',files=files)
def verify():
    guard()
    assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
    assert read(OLD/'collection.json')['files']==signature()
def prepare():
    if not (D/'bank.json').exists():collect()
    hashes=read(D/'bank.json')
    assert len(hashes)==512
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
    for sp in SPLITS:
        with np.load(out(303)/(sp+'.npz')) as b:
            for row in zip(b['q'],b['z'],b['seed']):unique(*row)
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
            np.testing.assert_array_equal(b['z'][::2],-b['z'][1::2])
            assert np.all(b['z'][::2]<0)
            assert np.all((np.abs(b['z'])>=.75)==(sp=='OOD'))
    assert len(keys)==2048
    log('Check of 256 left-right paired worlds and 4 branch reproductions complete')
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
        with (ROOT/'logs'/f'E304-{s}.log').open('a') as f:
            p=sub.Popen([str(py),'-Bu',str(P/'bar_twins_eval.py'),str(s)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,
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
        from bar_twins_eval_report import publish
        publish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:
        from length_finish import pending,publish as send
        send([e for e in read(D/'entries.json') if pending(e)])
    except Exception:traceback.print_exc()
    verify()
    from finalize import finalize
    finalize('E304','E304')
    log('Publishing results')
if __name__=='__main__':
    if sys.argv[1]=='register':
        assert not (D/'manifest.json').exists() and not any(f.exists() for f in paths())
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
