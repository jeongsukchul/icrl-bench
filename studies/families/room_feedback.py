"""E336. Frozen policies on matched first-passage histories."""
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
import json
import room_spread as old

E='E336'
D=out(336)
PLAN=REPO/'research/protocols/20261222_room_feedback.md'
RULES=PLAN.read_text().split('## Inputs and design')[1].split('## Pre-registered verdict')[0].strip()
GPU=P/'feedback_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_room_336'
TASK={20:'Hard',40:'Room40'}
keys=list(itertools.product((40,20),SEEDS))
from feedback_paths import make_paths,unvisited,ES
def reps(d):return 4 if d==20 else 1
def model(d,s,m):return modeldir(83 if d==20 else 85,s)/(m+'Full.msgpack')
def testset(d):
    with np.load(ROOT/f'raw/E{56 if d==20 else 57}-42-DPT-ID.npz') as f:
        return f['world']
SETS=("OO","OU","UO","UU")
ARMS=old.KINDS
eq=np.testing.assert_array_equal
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dst(d,s):return ROOT/'raw'/f'E336-{d}-{s}.npz'
def paths():return [dst(d,s) for d,s in keys]
def inputs(d,s):
    test=testset(d)
    return dict(dim=d,seed=s,eval_seed=ES,protocol=digest(PLAN),modelcode=digest(CODE),
                **make_paths(d,s,test),**{k:np.frombuffer(model(d,s,k).read_bytes(),np.uint8) for k in old.FILES})
def meta():
    fs=[P/'bridge_paths.py',P/'feedback_paths.py',PLAN,Path(__file__),CODE,GPU,Path(old.__file__),
        P/'shape_publish.py',P/'public_options.py',P/'prefix_run.py',P/'prefix_world.py',P/'prefix_spec.py']
    for d,s in keys:
        fs.append(inp(d,s))
        with np.load(inp(d,s)) as b:
            eq(b['goals'][::reps(d)],testset(d))
            assert b['dim']==d and b['seed']==s and b['eval_seed']==ES
            assert b['protocol']==digest(PLAN) and b['modelcode']==digest(CODE)
            for m in old.FILES:
                f=model(d,s,m)
                c=read(f.with_suffix('.json'))
                assert digest(f)==c['sha'] and c['protocol']==digest(old.SPEC)
                assert f.read_bytes()==b[m].tobytes()
                fs.extend((f,f.with_suffix('.json')))
    return dict(experiment_id=E,baseline=['DPT','ASTEROID'],comparison_suite='room_feedback',
        comparison_variable='previous_by_reward',methods=ARMS,seeds=list(SEEDS),eval_seed=ES,
        noise_seed=2027400336,attempts=1,tags=[E,'icrl-comparison','darkroom-feedback'],
        training_budget='0 frozen E83 E85',evaluation_protocol='offline OO OU UO UU K40 ep5 H200/400 retained',
        primary='Room40 previous effect on ASTEROID-Gaussian8 stop response to reward pp',trigger='6 verified files',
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
    if d==40:
        upload(src)
        args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu feedback_gpu.py '+src.name+' '+f.name+' '+sig+' a6000']
    else:args=[sys.executable,'-Bu',str(GPU),str(src),str(f),sig,'v100']
    with (ROOT/'logs'/f'E336-{d}-{s}.log').open('a') as fh:
        while True:
            guard()
            v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
            if v.returncode!=75:break
            time.sleep(15)
        v.check_returncode()
    if d==40:
        sha=ssh('cd '+R+' && sha256sum '+f.name).split()[0]
        tmp=f.with_suffix('.incoming')
        sync(HOST+':'+R+'/'+f.name,str(tmp))
        assert digest(tmp)==sha and not f.exists()
        tmp.replace(f)
    log(f'E336 {TASK[d]} s{s} first reward queries complete')

def validate(d,b):
    n=d*d//5
    h=d*10
    count=n*reps(d)
    starts=b['starts']
    u=b['actions']
    goals=b['goals']
    assert starts.shape==(count,4,5,2) and u.shape==(count,4,5,h)
    assert u.min()>=0 and u.max()<5 and starts.min()>=0 and starts.max()<d
    assert np.all(b['overlap']>0) and np.all(b['overlap']<=1)
    assert np.all((b['end']>0)&(b['end']<h))
    eq(goals,testset(d).repeat(reps(d),0))
    eq(b['alternate'],unvisited(d,b,testset(d)))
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
        assert a['device'] in ((1,2,3) if d==40 else (0,2,4,7,1,5,6))
        goal=b['goals'].repeat(4,0)
        eq(a['goals'],goal)
        eq(a['actions'],b['actions'].reshape(-1,5*h));eq(a['starts'],b['starts'].reshape(-1,5,2))
        eq(a['length'],4*h+b['end'].repeat(8))
        eq(a['alternate'],b['alternate'].reshape(-1,2))
        goal=goal.repeat(2,0)
        eq(a['query'],np.column_stack((goal*2/(d-1)-1,np.full(len(goal),4/40),b['end'].repeat(8)/h)).astype('f'))
        eq(a['noise'],np.random.default_rng([2027400336,d,s]).standard_normal((n*reps(d),8,8,2)).astype('f').repeat(8,0))
        p=a['prob'].astype(float)
        assert p.shape==(8*reps(d)*n,5,8,5) and np.isfinite(p).all() and p.min()>=0
        np.testing.assert_allclose(p.sum(-1),1,atol=1e-6,rtol=0)
        eq(p[:,:3],np.broadcast_to(p[:,:3,:1],p[:,:3].shape))
        p=p.mean(2)
        return p[:,:,4].reshape(n,reps(d),4,2,5)

def effects(x):
    a,b,c,d=x.T
    return dict(previous=(c+d-a-b)/2,current=(b+d-a-c)/2,total=d-a,interaction=d-c-b+a)

def verdict(v):
    dec='on hold'
    if v['mean']>=7 and min(v['seeds'])>0 and v['ci'][0]>0:dec='supported'
    elif v['ci'][1]<7:dec='rejected'
    return dec+' · hypothesis that on Room40, changing the start condition of the past failure history increases the ASTEROID−Gaussian8 difference in the stop-probability increase caused by the first reward by at least 7%p'

def finish():
    jobs=[];stats={}
    table=['|Condition|Method|Stop with reward %|Stop without reward %|Response %p|Response versus DPT %p|Versus ASTEROID %p|','|---|---|---:|---:|---:|---:|---:|']
    contrast=['|Grid|Method difference|Measure|Effect|%p [95%]|Seeds 42·43·44|','|---|---|---|---|---:|---|']
    for d,case in TASK.items():
        data=np.stack([checked(d,s) for s in SEEDS])
        agg=data.mean((1,2))
        for i,m in enumerate(ARMS):
            for seed,arr in zip(SEEDS,agg):
                row=dict(query=1)
                response=arr[:,0]-arr[:,1]
                for label,x,y in zip(SETS,arr,response):
                    for k,v in dict(hit=x[0,i],miss=x[1,i],response=y[i],vs_dpt=y[i]-y[0],vs_asteroid=y[i]-y[1]).items():
                        row[label+'/'+k]=float(v)
                row.update({k:float(v) for k,v in effects(response[:,i]).items()})
                md,rr=package(E,'DarkRoom Feedback',case+('-ASTEROID' if i==0 else '-DPT'),case+'-'+m,seed,
                    [row],eval_seed=ES,K=40,H=10*d,episode=5,history='retained',noise_seed=2027400336,rules=RULES)
                md['config'].update(comparison_suite='room_feedback',comparison_variable='previous_by_reward',training_budget='0 frozen E83 E85')
                jobs.append((md,rr))
            for label,x in zip(SETS,agg.mean(0)*100):
                y=x[0]-x[1]
                table.append(f'|{case} {label}|{m}|{x[0,i]:.4f}|{x[1,i]:.4f}|{y[i]:+.4f}|{y[i]-y[0]:+.4f}|{y[i]-y[1]:+.4f}|')
        n=d*d//5
        boot=np.random.default_rng([2027390336,d]).integers(n,size=(10000,n))
        results=stats[case]={}
        for i,m in enumerate(ARMS):
            if i==1:continue
            label='ASTEROID-'+m
            delta=(data[...,1]-data[...,i]).mean(2)*100
            results[label]={}
            for name,arr in [('response',delta[...,0]-delta[...,1]),('hit',delta[...,0]),('miss',delta[...,1])]:
                results[label][name]={}
                for k,z in effects(arr.transpose(1,0,2)).items():
                    if k not in ('previous','current'):continue
                    assert z.shape==(3,n)
                    low,high=np.percentile(z.mean(0)[boot].mean(1),[2.5,97.5])
                    v=results[label][name][k]=dict(mean=float(z.mean()),seeds=z.mean(1).tolist(),ci=[float(low),float(high)])
                    seeds=', '.join(f'{x:+.4f}' for x in v['seeds'])
                    contrast.append(f"|{case}|{label}|{name}|{k}|{v['mean']:+.4f} [{low:+.4f}, {high:+.4f}]|{seeds}|")
    dec=verdict(stats['Room40']['ASTEROID-Gaussian8']['response']['previous'])
    lines=['# E336 · DarkRoom failure history and the additional effect of the first reward','',dec,'',RULES,'',
        'The first letter is the previous four episodes and the second the current episode. previous and current are U−O averaged over the other axis. The response is the stop probability with reward minus the stop probability without reward. 960 bundles per size. No unmeasured paths.','',
        *contrast,'',*table,'','[Statistics](E336/statistics.json) · Fable limit [unverified]']
    assert len(jobs)==30
    write(D/'statistics.json',verdict=dec,stats=stats)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report(E,lines,dec,paths(),lambda:jobs)
    log(E+' '+dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(40,s).exists() for s in SEEDS):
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
