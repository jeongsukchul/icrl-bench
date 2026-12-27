"""Registered paired DarkRoom sample intervention, no training."""
import json
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,SPEC,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
D=out(324)
PLAN=REPO/'research/protocols/20261222_room_spread.md'
GPU=P/'room_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_room_324'
ES=2026125324
TASK={10:'Easy',20:'Hard'}
KINDS=['DPT','ASTEROID','Point','Gaussian8','FM8']
FILES=KINDS+['FitPoint','FitGaussian','FitFM']
ARMS=[k+'Full' for k in KINDS]+['Gaussian8Mean','FM8Mean']
keys=list(itertools.product((20,10),SEEDS))
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E324-{d}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def paths():return [dst(d,s,m) for d,s in keys for m in ARMS]
def model(d,s,m):return modeldir(83 if d==20 else 84,s)/(m+'Full.msgpack')
def bank(d,s):
    g=np.indices((d,d)).reshape(2,-1).T
    np.random.RandomState(0).shuffle(g)
    g=g[4*len(g)//5:]
    with np.load(ROOT/f'raw/E{56 if d==20 else 55}-42-DPT-ID.npz') as prev:np.testing.assert_array_equal(g,prev['world'])
    starts=np.zeros((2,len(g),40,2),dtype='i')
    starts[1]=np.random.default_rng([ES,d]).integers(d,size=starts[1].shape)
    return dict(dim=d,seed=s,eval_seed=ES,world=g,starts=starts,modelcode=digest(CODE),protocol=digest(PLAN),
        **{m:np.frombuffer(model(d,s,m).read_bytes(),np.uint8) for m in FILES})
def meta():
    fs=[Path(__file__),PLAN,SPEC,GPU,CODE,P/'prefix_world.py',P/'shape_publish.py',P/'public_options.py']
    for d,s in keys:
        fs.append(inp(d,s))
        for m in FILES:
            f=model(d,s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(SPEC)
            fs.extend((f,f.with_suffix('.json')))
    return dict(experiment_id='E324',baseline='DPTFull',comparison_suite='room_spread',comparison_variable='sample_spread',
        methods=ARMS,seeds=list(SEEDS),eval_seed=ES,attempts=1,tags=['E324','icrl-comparison','room_spread'],
        training_budget='0 frozen E83 E84',evaluation_protocol='ID/OOD K40 Easy H100 Hard H200 public full',
        primary='FM8Full-FM8Mean paired normalized return',template='curves, paired CIs and runs',trigger='42 verified files',
        files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')
def upload(f):
    sync(str(f),HOST+':'+R+'/'+f.name)
    assert ssh('cd '+R+' && sha256sum '+f.name).split()[0]==digest(f)
def worker(k):
    d,s=k
    guard()
    if all(dst(d,s,m).exists() for m in ARMS):return
    src=inp(d,s)
    sig=digest(src)
    rem=d==20
    if rem:
        upload(src)
        args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu room_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
    else:args=[sys.executable,'-Bu',str(GPU),str(src),str(dest(d,s)),sig,'v100']
    with (ROOT/'logs'/f'E324-{d}-{s}.log').open('a') as fh:
        while True:
            guard()
            v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
            if v.returncode!=75:break
            time.sleep(20)
        v.check_returncode()
    if rem:
        for m in ARMS:
            f=dst(d,s,m)
            if f.exists():continue
            sha=ssh('cd '+R+' && sha256sum '+f.name).split()[0]
            tmp=f.with_suffix('.incoming')
            sync(HOST+':'+R+'/'+f.name,str(tmp))
            assert digest(tmp)==sha and not f.exists()
            tmp.replace(f)
    log(f'E324 {TASK[d]} s{s} 7 methods complete')
def checked(d,s,m):
    with np.load(dst(d,s,m)) as a:
        assert a['signature']==digest(inp(d,s)) and a['seed']==s and a['dim']==d and a['method']==m
        data=bank(d,s)
        for k in ('world','starts'):np.testing.assert_array_equal(a[k],data[k])
        x=a['actions']
        assert x.shape==(2,d*d//5,40,d*10) and x.max()<5
        p=a['starts'].copy()
        hits=[]
        for u in np.moveaxis(x,-1,0):
            p=(p+np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])[u]).clip(0,d-1)
            hits.append((p==data['world'][None,:,None]).all(-1))
        t=np.stack(hits,-1)
        r=t.sum(-1)
        np.testing.assert_array_equal(r,a['reward'])
        v=t.reshape(2,d*d//5,-1)
        return r,np.where(v.any(-1),v.argmax(-1)+1,400*d+1)
RULES='[ground-truth reference] The actual goal is for training supervision·environment scoring. [heuristic] The expert label of the original training is the shortest move with second-axis priority, then stop. [heuristic] The ASTEROID initial expert demonstrations are for training only. The two Mean methods [mixed · includes heuristic] replace, [heuristic] at inference, the 8 samples with 8 copies of the mean.'
def finish():
    stats={}
    jobs=[]
    pre=['E84 Easy 10×10 H100 20 goals, E83 Hard 20×20 H200 80 goals. For each, ID starts at the origin and OOD at a uniform start every episode, with the same goals reused. K40 full history kept. Evaluation 2026125324, models 42·43·44. Cost·budget·violation rate are undefined.','',RULES,'']
    table=['|Difficulty|Split|Method|Cumulative Return|Versus DPT|Versus ASTEROID|Actions until first reward|','|---|---|---|---:|---:|---:|---:|']
    curves=['# E324 · per-episode means and same-task paired differences','',*pre,'|Difficulty|Split|Method|Seed|Episode|Return|Cumulative Return|Cost|Violation rate|','|---|---|---|---|---|---|---|---|---|']
    paired=['|Difficulty|Split|Original−mean|Cumulative Return difference|Normalized %p [95%]|Per-seed %p|','|---|---|---|---:|---|---|']
    rs=[]
    for d,case in TASK.items():
        st=stats[case]={}
        a=[[checked(d,s,m) for s in SEEDS] for m in ARMS]
        reward=np.array([[t[0] for t in row] for row in a])
        first=np.array([[t[1] for t in row] for row in a])
        for j,m in enumerate(ARMS):
            for i,s in enumerate(SEEDS):
                rows=[dict(episode=t+1) for t in range(40)]
                for sid,sp in enumerate(SPLITS):
                    for label,ref in [('',None),('-DPT',0),('-ASTEROID',1)]+([('-Mean',j+2)] if j in (3,4) else []):
                        v=reward[j,i,sid]
                        if ref is not None:v=v-reward[ref,i,sid]
                        for t,(r,c) in enumerate(zip(v.mean(0),v.cumsum(1).mean(0))):
                            curves.append(f'|{case}|{sp}|{m}{label}|{s}|{t+1}|{r:.6f}|{c:.6f}|not applicable|not applicable|')
                            if ref is None:rows[t].update({sp+'/reward':float(r),sp+'/cumulative_return':float(c)})
                md,row=package('E324','DarkRoom sample spread',case+'-DPTFull',case+'-'+m,s,rows,
                   eval_seed=ES,K=40,H=10*d,history='retained',trials_per_split=d*d//5,rules=RULES)
                md['job_type']='eval'
                md['config'].update(comparison_suite='room_spread',comparison_variable='sample_spread',training_budget='0 frozen')
                jobs.append((md,row))
        for sid,sp in enumerate(SPLITS):
            st[sp]={}
            v=reward[:,:,sid].sum(-1)
            for j,m in enumerate(ARMS):
                table.append(f'|{case}|{sp}|{m}|{v[j].mean():.5f}|{(v[j]-v[0]).mean():+.5f}|{(v[j]-v[1]).mean():+.5f}|{first[j,:,sid].mean():.3f}|')
            ix=np.random.default_rng(2027390324+d).integers(v.shape[-1],size=(10000,v.shape[-1]))
            for j in (3,4):
                diff=v[j]-v[j+2]
                norm=diff/(4*d)
                lo,hi=np.quantile(norm.mean(0)[ix].mean(1),[.025,.975])
                m=ARMS[j]
                st[sp][m]=dict(mean=norm.mean(),ci=[lo,hi],seeds=norm.mean(1).tolist(),delta=diff.mean())
                seeds=', '.join(f'{a:+.4f}' for a in norm.mean(1))
                paired.append(f'|{case}|{sp}|{m}|{diff.mean():+.5f}|{norm.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]|{seeds}|')
        rs.append((st['ID']['FM8Full'],st['OOD']['FM8Full']))
    yes=all(a['mean']>=1 and a['ci'][0]>0 and b['mean']>0 for a,b in rs)
    dec=('supported' if yes else 'rejected' if any(a['ci'][1]<1 for a,b in rs) else 'on hold')+' · at both difficulties, ID practical advantage and positive OOD of keeping FM8 samples over mean replacement'
    lines=['# E324 · DarkRoom Easy·Hard sample-variance intervention','',dec,'',*pre,'An inference-time intervention on frozen policies. The distribution shift of the mean input remains. Without a first reward the value is computed as 40H+1.','',*paired,'',*table,'','[Loading repair](E324/amendment.md) · [all episodes and paired differences](E324/episodes.md) · [statistics](E324/statistics.json) · Fable limit [unverified]']
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    write(D/'statistics.json',verdict=dec,stats=stats)
    report('E324',lines,dec,paths(),lambda:jobs)
    log('E324 '+dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(20,s,m).exists() for m in ARMS for s in SEEDS):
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
    finalize('E324','E324')
    log('E324 verification and publishing complete')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not any(f.exists() for f in paths())
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        for k in keys:write(inp(*k),**bank(*k))
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError

