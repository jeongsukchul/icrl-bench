"""E351. A reward-location swap on a common conditioned random walk."""
import json
from functools import lru_cache
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,SPEC,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
from location_rules import MOVES,KINDS,ARMS,arms,design,verdict
D=out(351)
PLAN=REPO/'research/protocols/20261222_room_location.md'
GPU=P/'location_gpu.py'
HELP=P/'location_rules.py'
CODE=P/'prefix_model.py'
R='icrl_room_351'
TASK={10:'Easy',20:'Hard'}
FILES=(*KINDS,'FitPoint','FitGaussian','FitFM')
keys=list(itertools.product((20,10),SEEDS))
eq=np.testing.assert_array_equal
def es(d,s):return 2039610351+100*d+s
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E351-{d}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def paths():return [dst(d,s,m) for d,s in keys for m in ARMS]
def model(d,s,m):return modeldir(83 if d==20 else 84,s)/(m+'Full.msgpack')
def old(d):return ROOT/f'raw/E{56 if d==20 else 55}-42-DPT-ID.npz'
@lru_cache(None)
def make(d):
    g=np.indices((d,d)).reshape(2,-1).T
    np.random.RandomState(0).shuffle(g)
    g=g[4*len(g)//5:]
    with np.load(old(d)) as prev:eq(g,prev['world'])
    return design(d,g)
def bank(d,s):
    return dict(dim=d,seed=s,eval_seed=es(d,s),**make(d),modelcode=digest(CODE),helper=digest(HELP),protocol=digest(PLAN),
        **{m:np.frombuffer(model(d,s,m).read_bytes(),np.uint8) for m in FILES})
def meta():
    fs=[Path(__file__),PLAN,SPEC,GPU,HELP,CODE,P/'prefix_world.py',P/'shape_publish.py',P/'public_options.py']
    for d,s in keys:
        fs.extend((old(d),inp(d,s)))
        for m in FILES:
            f=model(d,s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(SPEC)
            fs.extend((f,f.with_suffix('.json')))
    return dict(experiment_id='E351',baseline='DPTSame',comparison_suite='room_location',comparison_variable='reward_location',
        methods=ARMS,seeds=list(SEEDS),eval_seed=[es(*k) for k in keys],attempts=1,tags=['E351','icrl-comparison','room-location'],
        training_budget='0 frozen E83 E84',evaluation_protocol='K2 full ID origin / controlled OOD midpoint Hard 38 Easy 7 disjoint pairs x 16 walks',
        primary='Hard OOD FM8 Same-Z optimal direction and realized return',threshold_pp=[5,1],expected=96,
        template='curves, paths, paired intervals and runs',trigger='96 verified files',files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')
def confirm(d):
    b=make(d)
    x=np.zeros((*b['paths'].shape[:2],2),int)
    goal=b['world'][:,None]
    hits=[]
    for step in np.moveaxis(b['paths'],-1,0):
        x=(x+MOVES[step]).clip(0,d-1)
        hits.append((x[:,:,None]==goal).all(-1))
    eq(np.sum(hits,0),1)
    t=np.argmax(hits,axis=0)
    eq(t[:,:8,0]<t[:,:8,1],True);eq(t[:,8:,0]>t[:,8:,1],True)
    assert np.all(np.abs(b['world'][:,0]-b['world'][:,1]).sum(1)>=2)
    eq(b['world'].sum(1),2*b['starts'][1])
    eq((b['world'][:,0]==b['world'][:,1]).sum(-1),1)
def upload(f):
    sync(str(f),HOST+':'+R+'/'+f.name)
    assert ssh('cd '+R+' && sha256sum '+f.name).split()[0]==digest(f)
def worker(k):
    d,s=k
    guard()
    if all(dst(d,s,m).exists() for m in ARMS):return
    src=inp(d,s)
    sig=digest(src)
    uploaded=False
    with (ROOT/'logs'/f'E351-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in ([True,False] if d==20 else [False,True]):
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu location_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
                else:args=[sys.executable,'-Bu',str(GPU),str(src),str(dest(d,s)),sig,'v100']
                v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
                if v.returncode!=75:break
            if v.returncode!=75:break
            time.sleep(8)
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
    log(f'E351 {TASK[d]} s{s} 16 arms complete')
def audit(k):
    d,s=k
    b=make(d)
    goal=b['world'][None,:,None,:,:]
    other=goal[:,:,:,::-1,:]
    start=b['starts'][:,:,None,None,:]
    cand=(start[...,None,:]+MOVES).clip(0,d-1)
    closer=abs(cand-goal[...,None,:]).sum(-1)<abs(start-goal).sum(-1,keepdims=True)
    eq(closer[1].sum(-1),1)
    eq((closer[1,:,:,0]&closer[1,:,:,1]).any(-1),False)
    out={}
    for kind in KINDS:
        for arm in arms(kind):
            name=kind+arm
            with np.load(dst(d,s,name)) as data:z=dict(data)
            assert z['signature']==digest(inp(d,s)) and z['method']==name and z['dim']==d and z['seed']==s and z['eval_seed']==es(d,s)
            assert (z['target']=='a6000' and int(z['device']) in (1,2,3)) or (z['target']=='v100' and int(z['device']) in (0,1,2,4,5,6,7))
            for key in ('world','starts','paths'):eq(z[key],b[key])
            a=z['actions'];p=z['prob'].astype(float)
            assert a.shape==(2,len(b['world']),16,2,d*10) and a.max()<=4
            assert p.shape==a.shape[:-1]+(5,) and p.min()>=0
            np.testing.assert_allclose(p.sum(-1),1,rtol=0,atol=1e-6)
            x=start
            for t in range(d*10):
                x=(x+MOVES[a[...,t]]).clip(0,d-1)
                eq((x==goal).all(-1),z['reward'][...,t])
            if arm=='Same':ref=z
            elif arm=='Both':
                np.testing.assert_allclose(p,ref['prob'][:,:,:,::-1],atol=32*np.finfo('f').eps,rtol=0)
                eq(a[...,0],ref['actions'][:,:,:,::-1,0])
            rew=z['reward'].sum(-1).astype(float)
            v=out[name]=dict(score=rew,return_pct=rew*(10/d),hit=100.*(rew>0),direction=100.*(p*closer).sum(-1))
            if kind in KINDS[2:]:
                y=z['z'].astype(float)
                assert np.isfinite(y).all() and y.shape==a.shape[:-1]+(8 if kind.endswith('8') else 1,2)
                np.testing.assert_allclose(y,ref['z'][:,:,:,::-1] if arm in ('Z','Both') else ref['z'],rtol=0,atol=32*np.finfo('f').eps)
                diff=((goal[...,None,:]-((y+1)*(d-1)/2))**2-(other[...,None,:]-((y+1)*(d-1)/2))**2).sum(-1)
                v['nearest']=100.*((diff<0)+.5*(diff==0)).mean(-1)
    return out

def finish(results):
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    stats={};jobs=[];curves=[];pairs=[];summary=[]
    for d,case in TASK.items():
        n=len(make(d)['world'])
        ix=np.random.default_rng([2039620351,d]).integers(n,size=(10000,n))
        def stat(x):
            v=x.mean((2,3))
            lo,hi=np.percentile(v.mean(0)[ix].mean(-1),[2.5,97.5])
            return dict(mean=float(v.mean()),lo=float(lo),hi=float(hi),seeds=v.mean(-1).tolist())
        stats[case]={}
        for index,sp in enumerate(SPLITS):
            q=stats[case][sp]={}
            vals={m:{k:np.stack([results[d,s][m][k][index] for s in SEEDS]) for k in results[d,SEEDS[0]][m]} for m in ARMS}
            for name,v in vals.items():
                for k,x in v.items():q[name+'/'+k]=stat(x)
                for base in ('DPTSame','ASTEROIDSame','PointSame','Gaussian8Same'):
                    q[name+'-'+base+'/score']=stat(v['score']-vals[base]['score'])
                summary.append(f"|{case}|{sp}|{name} [mixed · includes heuristic]|{1+q[name+'/score']['mean']:.5f}|—|—|"+'|'.join(f"{q[name+'-'+base+'/score']['mean']:+.5f}" for base in ('DPTSame','ASTEROIDSame'))+'|')
                for seed,x in zip([*SEEDS,'mean'],[*q[name+'/score']['seeds'],q[name+'/score']['mean']]):
                    for ep,y in [(1,1.),(2,x)]:
                        curves.append(f'|{case}|{sp}|{name} [mixed · includes heuristic]|{seed}|{ep}|{y:.6f}|—|—|{y+ep-1:.6f}|—|—|—|')
            for m in KINDS:
                for k in vals[m+'Same']:
                    v={arm:vals[m+arm][k] for arm in arms(m)}
                    for arm in arms(m)[1:]:q[m+'/'+arm+'/'+k]=stat(v['Same']-v[arm])
                    if 'Z' in v:
                        q[m+'/Read-Both/'+k]=stat(v['Read']-v['Both'])
                        q[m+'/interaction/'+k]=stat(v['Same']-v['Z']-v['Read']+v['Both'])
            for k,v in q.items():
                pairs.append(f"|{case}|{sp}|{k} [mixed · includes heuristic]|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|"+' / '.join(f'{x:.6f}' for x in v['seeds'])+'|—|—|')
        for m in ARMS:
            for j,s in enumerate(SEEDS):
                rows=[dict(episode=i) for i in (1,2)]
                for sp,q in stats[case].items():
                    y=q[m+'/score']['seeds'][j]
                    for ep,row in enumerate(rows):
                        row[sp+'/episode']=ep+1
                        row[sp+'/return']=y if ep else 1.
                        row[sp+'/cumulative_return']=1+ep*y
                    for label,t in q.items():
                        if label.startswith(m+'/') or label.startswith(m+'-'):
                            rows[-1][sp+'/'+label[len(m):].lstrip('/').replace('-','vs_',1)]=t['seeds'][j]
                        elif m.endswith('Same') and label.startswith(m[:-4]+'/'):
                            rows[-1][sp+'/paired_'+label.split('/',1)[1]]=t['seeds'][j]
                md,rr=package('E351','DarkRoom location',case+'-DPTSame',case+'-'+m,s,rows,eval_seed=es(d,s),K=2,H=d*10,
                    retained_history=True,trials_per_split=n*32,goal_pairs=n,rules=rules)
                md['job_type']='eval'
                md['config'].update(comparison_suite='room_location',comparison_variable='reward_location',training_budget='0 frozen E83 E84')
                jobs.append((md,rr))
    dec=verdict(stats)
    head=['# E351 · DarkRoom reward location and return','',dec,'',rules,'','OOD is a controlled evaluation that restarts from the midpoint. The criteria are a 5%p first-direction and a 1%p episode-2 reward difference for Hard OOD FM8 Same−Z.','']
    table=['|Difficulty|Split|Item|Mean|Pair-resampling 95%|42 / 43 / 44|Mean Cost|Episode violation rate|','|'+'---|'*8]
    lines=head+table+[x for x in pairs if '/Z/direction ' in x or '/Z/return_pct ' in x or '/Both/return_pct ' in x]+['',
        '|Difficulty|Split|Method|Cumulative Return|Mean Cost|Episode violation rate|Versus DPTSame|Versus ASTEROIDSame|','|'+'---|'*8,*summary,'',
        '[All episodes](E351/episodes.md) · [all paired differences](E351/contrasts.md) · [statistics](E351/statistics.json)']
    (D/'episodes.md').write_text('\n'.join(head+['|Difficulty|Split|Method|Seed|k|Return|Cost|Episode violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|'+'---|'*12,*curves])+'\n')
    (D/'contrasts.md').write_text('\n'.join(head+['Method/intervention/metric is Same minus the given intervention. Read-Both is the direct difference of the two values, and interaction is (Same−Z)−(Read−Both). score is the episode-2 score, return_pct the % relative to H, hit the reach rate %, direction the probability of the correct first action %, and nearest the sample reading rate %. Probability differences are in %p.','']+table+pairs)+'\n')
    assert len(jobs)==len(paths())==96
    write(D/'statistics.json',verdict=dec,stats=stats)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E351',lines,dec,paths(),lambda:jobs)
    log('E351 '+dec)

def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        for d in TASK:confirm(d)
        if any(not path.exists() for path in paths()):
            ssh('umask 077; mkdir -p '+R)
            for file in (GPU,CODE,HELP):upload(file)
        def run(k):
            worker(k)
            return audit(k)
        with ThreadPoolExecutor(6) as pool:results=dict(zip(keys,pool.map(run,keys)))
        guard(True)
        assert set((ROOT/'raw').glob('E351-*.npz'))==set(paths())
        finish(results)
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],check=True,timeout=360)
    except sub.SubprocessError as err:log(str(err))
    guard(True)
    from finalize import finalize
    finalize('E351','E351')
    log('E351 verification and publishing complete')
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

