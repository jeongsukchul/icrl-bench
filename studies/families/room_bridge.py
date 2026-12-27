"""E335. Frozen policies on matched first-passage histories."""
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
import json
import room_spread as old

E='E335'
D=out(335)
PLAN=REPO/'research/protocols/20261222_room_bridge.md'
RULES=PLAN.read_text().split('## Inputs and design')[1].split('## Pre-registered verdict')[0].strip()
GPU=P/'bridge_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_room_335'
TASK=old.TASK
keys=old.keys
import hashlib
from bridge_paths import make
ES=2026125335
SETS=("OO","OU","UO","UU")
ARMS=old.KINDS
eq=np.testing.assert_array_equal
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dst(d,s):return ROOT/'raw'/f'E335-{d}-{s}.npz'
def paths():return [dst(d,s) for d,s in keys]
def inputs(d,s):
    bank=old.bank(d,s)
    cells=np.indices((d,d)).reshape(2,-1).T
    np.random.RandomState(0).shuffle(cells)
    test=bank['world'];eq(cells[-len(test):],test)
    walks=make(d,s,test,ES)
    return dict(dim=d,seed=s,eval_seed=ES,protocol=digest(PLAN),modelcode=digest(CODE),
                **walks,**{k:bank[k] for k in old.FILES})
def meta():
    old.guard(True)
    fs=[P/'bridge_paths.py',PLAN,Path(__file__),CODE,GPU,Path(old.__file__),old.D/'manifest.json',
        P/'shape_publish.py',P/'public_options.py',P/'prefix_run.py',P/'prefix_world.py',P/'prefix_spec.py']
    for d,s in keys:
        fs.append(inp(d,s))
        with np.load(inp(d,s)) as b:
            for k,v in inputs(d,s).items():eq(b[k],v)
        for m in ARMS:
            f=old.model(d,s,m).with_suffix('.json')
            rows=read(f)['rows']
            assert len(rows)==40 and rows[-1]['train/updates']==4000
            assert rows[-1]['train/labels']==(1280 if m=='ASTEROID' else 512*40)*10*d
            fs.append(f)
    return dict(experiment_id=E,baseline=['DPT','ASTEROID'],comparison_suite='room_bridge',
        comparison_variable='previous_and_current_start',methods=ARMS,seeds=list(SEEDS),eval_seed=ES,
        noise_seed=2027400335,attempts=1,tags=[E,'icrl-comparison','darkroom-bridge'],
        training_budget='0 frozen E83 E84',evaluation_protocol='offline OO OU UO UU K40 ep5 H100/200 retained',
        primary='Hard previous start effect on ASTEROID-Gaussian8 first reward stop pp',trigger='6 verified files',
        template='policy probabilities, crossed histories, paired CIs and W&B',
        files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')
def upload(f):
    sync(str(f),HOST+':'+R+'/'+f.name)
    assert ssh('cd '+R+' && sha256sum '+f.name).split()[0]==digest(f)
def worker(key):
    guard()
    d,s=key
    f=dst(d,s)
    if f.exists():return
    src=inp(d,s)
    sig=digest(src)
    if d==20:
        upload(src)
        args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu bridge_gpu.py '+src.name+' '+f.name+' '+sig+' a6000']
    else:args=[sys.executable,'-Bu',str(GPU),str(src),str(f),sig,'v100']
    with (ROOT/'logs'/f'E335-{d}-{s}.log').open('a') as fh:
        while True:
            guard()
            v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
            if v.returncode!=75:break
            time.sleep(15)
        v.check_returncode()
    if d==20:
        sha=ssh('cd '+R+' && sha256sum '+f.name).split()[0]
        tmp=f.with_suffix('.incoming')
        sync(HOST+':'+R+'/'+f.name,str(tmp))
        assert digest(tmp)==sha and not f.exists()
        tmp.replace(f)
    log(f'E335 {TASK[d]} s{s} first reward queries complete')

def validate(d,b):
    n=d*d//5
    h=d*10
    starts=b['starts']
    u=b['actions']
    goals=b['goals']
    assert starts.shape==(n*4,4,5,2) and u.shape==(n*4,4,5,h)
    assert u.min()>=0 and u.max()<5 and starts.min()>=0 and starts.max()<d
    assert np.all(b['overlap']>0) and np.all(b['overlap']<=1)
    assert np.all((b['end']>0)&(b['end']<h))
    eq(goals,np.repeat(goals[::4],4,0))
    assert len(np.unique(goals,axis=0))==n
    for x in (starts,u):
        eq(x[:,0,:4],x[:,1,:4]);eq(x[:,2,:4],x[:,3,:4])
        eq(x[:,0,4],x[:,2,4]);eq(x[:,1,4],x[:,3,4])
    eq(starts[:,:2,:4],0);eq(starts[:,::2,4],0)
    assert np.all(starts[:,2:,:4].sum(-1)>0) and np.all(starts[:,1::2,4].sum(-1)>0)
    assert (starts!=goals[:,None,None]).any(-1).all()
    pos=starts.copy()
    at=np.full(pos.shape[:-1],h+1)
    for t in range(h):
        act=u[...,t]
        pos[...,0]+=(act==0).astype(int)-(act==1)
        pos[...,1]+=(act==2).astype(int)-(act==3)
        pos=pos.clip(0,d-1)
        at=np.where((pos==goals[:,None,None]).all(-1)&(at>h),t+1,at)
    eq(at[:,:,:4],h+1)
    for c in range(4):
        eq(at[:,c,4],b['end'])
        eq(u[np.arange(len(goals)),c,4,b['end']-1],b['last'])
def checked(d,s):
    n=d*d//5;h=10*d
    with np.load(dst(d,s)) as a,np.load(inp(d,s)) as b:
        validate(d,b)
        assert a['signature']==digest(inp(d,s)) and a['dim']==d and a['seed']==s
        assert a['device'] in ((1,2,3) if d==20 else (0,2,4,7,1,5,6))
        goal=b['goals'].repeat(4,0)
        eq(a['goals'],goal)
        eq(a['actions'],b['actions'].reshape(-1,5*h));eq(a['starts'],b['starts'].reshape(-1,5,2))
        eq(a['length'],4*h+b['end'].repeat(4))
        eq(a['query'],np.column_stack((goal*2/(d-1)-1,np.full(len(goal),4/40),b['end'].repeat(4)/h)).astype('f'))
        eq(a['noise'],np.random.default_rng([2027400335,d,s]).standard_normal((4*n,8,8,2)).astype('f').repeat(4,0))
        p=a['prob'].astype(float)
        assert p.shape==(16*n,5,8,5) and np.isfinite(p).all() and p.min()>=0
        np.testing.assert_allclose(p.sum(-1),1,atol=1e-6,rtol=0)
        eq(p[:,:3],np.broadcast_to(p[:,:3,:1],p[:,:3].shape))
        p=p.mean(2)
        keep=((goal[:,None]+MOVES).clip(0,d-1)==goal[:,None]).all(-1)
        return np.stack((p[:,:,4],(p*keep[:,None]).sum(-1)),axis=-1).reshape(n,4,4,5,2)

def effects(x):
    a,b,c,d=x.T
    return dict(previous=(c+d-a-b)/2,current=(b+d-a-c)/2,total=d-a,interaction=d-c-b+a)

def verdict(v):
    dec='on hold'
    if v['mean']>=7 and min(v['seeds'])>0 and v['ci'][0]>0:dec='supported'
    elif v['ci'][1]<7:dec='rejected'
    return dec+' · hypothesis that changing the start condition of the past four Hard episodes increases the ASTEROID−Gaussian8 difference in stop probability right after the first reward by at least 7%p'
def finish():
    jobs=[];stats={}
    table=['|Condition|Method|Stop %|Stay %|Stop versus DPT %p|Versus ASTEROID %p|','|---|---|---:|---:|---:|---:|']
    contrasts=['|Difficulty|Stop-probability difference|Effect|%p [95%]|Seeds 42·43·44|','|---|---|---|---:|---|']
    for d,case in TASK.items():
        data=np.stack([checked(d,s) for s in SEEDS])
        agg=data.mean((1,2))
        for i,m in enumerate(ARMS):
            for seed,arr in zip(SEEDS,agg):
                row=dict(query=1)
                for label,x in zip(SETS,arr):
                    for k,v in dict(stop=x[i,0],stay=x[i,1],vs_dpt=x[i,0]-x[0,0],vs_asteroid=x[i,0]-x[1,0]).items():
                        row[label+'/'+k]=float(v)
                row.update({k:float(v) for k,v in effects(arr[:,i,0]).items()})
                md,rr=package(E,'DarkRoom Bridge',case+('-ASTEROID' if i==0 else '-DPT'),case+'-'+m,seed,
                    [row],eval_seed=ES,K=40,H=10*d,episode=5,history='retained',noise_seed=2027400335,rules=RULES)
                md['config'].update(comparison_suite='room_bridge',comparison_variable='previous_and_current_start',training_budget='0 frozen E83 E84')
                jobs.append((md,rr))
            for label,x in zip(SETS,agg.mean(0)*100):
                table.append(f'|{case} {label}|{m}|{x[i,0]:.4f}|{x[i,1]:.4f}|{x[i,0]-x[0,0]:+.4f}|{x[i,0]-x[1,0]:+.4f}|')
        n=d*d//5
        boot=np.random.default_rng([2027390335,d]).integers(n,size=(10000,n))
        results=stats[case]={}
        for i,m in enumerate(ARMS):
            if i==1:continue
            label='ASTEROID-'+m
            delta=(data[...,1,0]-data[...,i,0]).mean(2)*100
            results[label]={}
            for k,z in effects(delta.transpose(1,0,2)).items():
                assert z.shape==(3,n)
                low,high=np.percentile(z.mean(0)[boot].mean(1),[2.5,97.5])
                v=results[label][k]=dict(mean=float(z.mean()),seeds=z.mean(1).tolist(),ci=[float(low),float(high)])
                seeds=', '.join(f'{x:+.4f}' for x in v['seeds'])
                contrasts.append(f"|{case}|{label}|{k}|{v['mean']:+.4f} [{low:+.4f}, {high:+.4f}]|{seeds}|")
    dec=verdict(stats['Hard']['ASTEROID-Gaussian8']['previous'])
    lines=['# E335 · DarkRoom past failure history and current approach path','',dec,'',RULES,'',
        'The first letter is the previous four episodes and the second the current episode. previous and current are U−O averaged over the other axis, total is UU−OO, and interaction is UU−UO−OU+OO. Hard 960 bundles, Easy 240 bundles. No eligible ones missing.','',
        *contrasts,'',*table,'','[Statistics](E335/statistics.json) · Fable limit [unverified]']
    assert len(jobs)==30
    write(D/'statistics.json',verdict=dec,stats=stats)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report(E,lines,dec,paths(),lambda:jobs)
    log(E+' '+dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(20,s).exists() for s in SEEDS):
            ssh('umask 077; mkdir -p '+R)
            upload(GPU)
            upload(CODE)
        with ThreadPoolExecutor(6) as pool:list(pool.map(worker,keys))
        guard(True)
        finish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],check=True,timeout=360)
    except sub.SubprocessError as err:log(str(err))
    guard(True)
    from finalize import finalize
    finalize(E,E)
    log(E+' verification and publishing complete')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        old.guard(True)
        assert not any(f.exists() for f in paths())
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        for k in keys:
            bank=inputs(*k)
            validate(k[0],bank)
            print(k,len(bank['end']))
            write(inp(*k),**bank)
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
