"""E354. Cross within-episode temporal coupling with action sampling."""
import json
from functools import lru_cache
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,SPEC,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
from temporal_rules import MOVES,KINDS,ARMS,MODES,eligible,verdict
D=out(354)
PLAN=REPO/'research/protocols/20261222_room_temporal.md'
GPU=P/'temporal_gpu.py'
HELP=P/'temporal_rules.py'
CODE=P/'prefix_model.py'
R='icrl_room_354'
TASK={10:'Easy',20:'Hard'}
FILES=(*KINDS,'FitPoint','FitGaussian','FitFM')
keys=list(itertools.product((20,10),SEEDS))
eq=np.testing.assert_array_equal
def es(d,s):return 2039900354+100*d+s
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E354-{d}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def paths():return [dst(d,s,m) for d,s in keys for m in ARMS]
def model(d,s,m):return modeldir(83 if d==20 else 84,s)/(m+'Full.msgpack')
def old(d):return ROOT/f'raw/E{56 if d==20 else 55}-42-DPT-ID.npz'
@lru_cache(None)
def make(d,s):
    g=np.indices((d,d)).reshape(2,-1).T
    np.random.RandomState(0).shuffle(g)
    g=g[4*len(g)//5:]
    with np.load(old(d)) as prev:eq(g,prev['world'])
    starts=np.zeros((2,len(g),48,2),np.int32)
    starts[1]=np.random.default_rng(es(d,s)).integers(d,size=starts[1].shape)
    return dict(world=g.astype(np.int32),starts=starts)
LEGACY=(P/'persistence_gpu.py',P/'persistence_rules.py')
def prior(d,s):return ROOT/'raw'/f'E353-{d}-{s}-FFM8.npz'
def bank(d,s):
    path=prior(d,s)
    assert digest(path)==read(out(353)/'check.json')['sha256'][path.name]
    with np.load(path) as z:
        meta_old=dict(old_actions=z['actions'][:,:,:16],old_rewards=z['reward'][:,:,:16],
                      old_seed=z['eval_seed'],old_start=z['starts'][:,:,:16],old_target=z['target'])
    eq(meta_old['old_target'],'a6000' if d==20 and s in (43,44) else 'v100')

    return dict(dim=d,seed=s,eval_seed=es(d,s),**meta_old,**{p.stem:digest(p) for p in LEGACY},**make(d,s),modelcode=digest(CODE),helper=digest(HELP),protocol=digest(PLAN),
        **{m:np.frombuffer(model(d,s,m).read_bytes(),np.uint8) for m in FILES})
def meta():
    fs=[*LEGACY,Path(__file__),PLAN,SPEC,GPU,HELP,CODE,P/'prefix_world.py',P/'shape_publish.py',P/'public_options.py']
    for d,s in keys:
        fs.extend((old(d),prior(d,s),inp(d,s)))
        for m in FILES:
            f=model(d,s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(SPEC)
            fs.extend((f,f.with_suffix('.json')))
    return dict(experiment_id='E354',baseline='DPTBase',comparison_suite='room_temporal',comparison_variable='noise_and_action_time',
        methods=list(ARMS),seeds=list(SEEDS),eval_seed=[es(*k)+10000*j for k in keys for j in range(3)],attempts=1,tags=['E354','icrl-comparison','room-temporal'],
        training_budget='0 frozen E83 E84',evaluation_protocol='K1 complete public prefix, self rollout, ID origin OOD uniform, Hard 80 Easy 20 x 48 paths',
        primary='Hard OOD FM8 Hold-Base 32-step reward and total, ID preservation',min_gap=4,min_count=30,min_goals=20,expected=78,
        template='curves, paths, paired intervals and runs',trigger='78 verified files',files={str(f.relative_to(REPO)):digest(f) for f in fs})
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
    uploaded=False
    with (ROOT/'logs'/f'E354-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in [d==20 and s in (43,44)]:
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu temporal_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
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
    log(f'E354 {TASK[d]} s{s} 13 arms complete')
def audit(k):
    d,s=k
    b=make(d,s)
    import hashlib
    out={};data={}
    with np.load(prior(d,s)) as old_data:
        proof=hashlib.sha256(old_data['actions'][:,:,:16].tobytes()).hexdigest()
        eq(old_data['world'],b['world'])
    for m in ARMS:
        with np.load(dst(d,s,m)) as z:
            assert z['signature']==digest(inp(d,s)) and z['method']==m and z['dim']==d and z['seed']==s and z['eval_seed']==es(d,s)
            assert (z['target']=='a6000' and int(z['device']) in (1,2,3)) or (z['target']=='v100' and int(z['device']) in (0,1,2,4,5,6,7))
            for key in ('world','starts'):eq(z[key],b[key])
            assert z['proof']==proof
            a,r,y=z['actions'],z['reward'],z['samples']
        assert a.shape==r.shape==(*b['starts'].shape[:-1],10*d) and a.dtype==np.uint8 and a.max()<=4 and r.dtype==bool
        x=b['starts']
        for t in range(d*10):
            x=(x+MOVES[a[...,t]]).clip(0,d-1)
            eq((x==b['world'][None,:,None]).all(-1),r[...,t])
        kind,mode=ARMS[m]
        start=eligible(r)
        valid=start<=10*d-32
        if mode==0:
            data[kind]=a,r,y
            out[kind+'eligible']=valid
        else:
            ref,hit,z0=data[kind]
            t=eligible(hit)
            same=np.arange(10*d)<(t[...,None]+(mode==1) if mode!=4 else np.ones_like(t[...,None]))
            eq(a[same],ref[same])
            if mode!=4:
                eq(t,start)
                eq(y[:,0],z0[:,0])
        w=np.take_along_axis(r,np.minimum(start[...,None]+np.arange(32),10*d-1),-1)
        out[m+'/window']=w.sum(-1,dtype=float)
        out[m+'/streak']=w.cumprod(-1).sum(-1,dtype=float)
        out[m+'/score']=r.sum(-1,dtype=float)
        out[m+'/hit']=100.*r.any(-1)
        assert y.shape[:2]==(int(valid.sum()),32) and np.isfinite(y).all()
        if kind.endswith('8'):
            assert y.shape[-2:]==(8,2)
            motion=np.zeros_like(valid,dtype=float)
            motion[valid]=np.linalg.norm(np.diff(y.astype(float),axis=1),axis=-1).mean((1,2))
            out[m+'/motion']=motion
    return out
def summarize(v,d):
    mask=v['FM8eligible']
    n=mask.shape[1]
    ix=np.random.default_rng([2039910354,d]).integers(n,size=(10000,n))
    weights=np.array([np.bincount(row,minlength=n) for row in ix],float)
    def calc(valid):
        num=valid.sum((1,2))
        den=weights@valid.sum(-1).T
        def stat(x):
            if not den.min():return None
            sums=(x*valid).sum(-1)
            seeds=sums.sum(-1)/num
            samples=((weights@sums.T)/den).mean(1)
            lo,hi=np.percentile(samples,[2.5,97.5])
            return dict(mean=float(seeds.mean()),lo=float(lo),hi=float(hi),seeds=seeds.tolist())
        return stat
    full=calc(np.ones_like(mask))
    q={}

    for kind in KINDS:
        keep=v[kind+'eligible']
        q[kind+'counts']=keep.sum((1,2)).tolist()
        q[kind+'goals']=int(keep.any((0,2)).sum())
        cond=calc(keep)
        for m,(k,i) in ARMS.items():
            if kind!=k:continue
            for metric in ('score','hit'):
                x=v[m+'/'+metric]
                q[m+'/'+metric]=full(x)
                for name in KINDS:
                    q[m+'-'+name+'/'+metric]=full(x-v[name+'Base/'+metric])
                if i:q[m+'-Base/'+metric]=full(x-v[kind+'Base/'+metric])
            if i==4:continue
            for metric in ('window','streak','motion'):
                if m+'/'+metric not in v:continue
                x=v[m+'/'+metric]
                q[m+'/'+metric]=cond(x)
                if i:q[m+'-Base/'+metric]=cond(x-v[kind+'Base/'+metric])
        if kind.endswith('8'):
            for metric in ('score','window','streak','motion'):
                stat=full if metric=='score' else cond
                b,h,m,c=[v[kind+t+'/'+metric] for t in MODES[:4]]
                for label,x in [('Both-Mode',c-m),('Both-Hold',c-h),('Both-interaction',c-m-h+b)]:
                    q[kind+label+'/'+metric]=stat(x)
    return q

def finish(results):
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    stats={};jobs=[];curves=[];pairs=[];summary=[];primary=[]
    for d,case in TASK.items():
        stats[case]={}
        for j,sp in enumerate(SPLITS):
            v={k:np.stack([results[d,s][k][j] for s in SEEDS]) for k in results[d,SEEDS[0]]}
            q=stats[case][sp]=summarize(v,d)
            for p in ('FM8','Gaussian8'):
                primary.append(f"{case} {sp} {p} valid paths {q[p+'counts']}, {q[p+'goals']} valid goals")
            for k,t in q.items():
                if k.endswith(('counts','goals')):continue
                row=f"|{case}|{sp}|{k} [mixed · includes heuristic]|"
                if t is None:row+='[unverified]|—|—|—|—|'
                else:row+=f"{t['mean']:.6f}|[{t['lo']:.6f}, {t['hi']:.6f}]|"+' / '.join(f'{x:.6f}' for x in t['seeds'])+'|—|—|'
                pairs.append(row)
            for m in ARMS:
                val=q[m+'/score']
                win=q.get(m+'/window')
                score=val['mean']
                summary.append(f"|{case}|{sp}|{m} [mixed · includes heuristic]|{score:.6f}|—|—|"+'|'.join(f"{q[m+'-'+base+'/score']['mean']:+.6f}" for base in KINDS[:2])+'|'+(f"{win['mean']:.6f}" if win else ('not applicable' if m.endswith('Search') else '[unverified]'))+'|')
                for s,y in zip([*SEEDS,'mean'],[*val['seeds'],score]):
                    curves.append(f'|{case}|{sp}|{m} [mixed · includes heuristic]|{s}|1|{y:.6f}|—|—|{y:.6f}|—|—|—|')
        for m in ARMS:
            for j,s in enumerate(SEEDS):
                row=dict(episode=1)
                for sp,q in stats[case].items():
                    row[sp+'/episode']=1
                    if not m.endswith('Search'):row[sp+'/eligible']=q[ARMS[m][0]+'counts'][j]
                    row[sp+'/return']=row[sp+'/cumulative_return']=q[m+'/score']['seeds'][j]
                    for k,t in q.items():
                        if not isinstance(t,dict):continue
                        if k.startswith((m+'/',m+'-')):
                            row[sp+'/'+k[len(m):].lstrip('/').replace('-','vs_',1)]=t['seeds'][j]
                md,rr=package('E354','DarkRoom temporal',case+'-DPTBase',case+'-'+m,s,[row],eval_seed=es(d,s),block_seeds=[es(d,s)+10000*h for h in range(3)],intervention=MODES[ARMS[m][1]],K=1,H=d*10,
                    retained_history=True,trials_per_split=len(make(d,s)['world'])*48,rules=rules)
                md['job_type']='eval'
                md['config'].update(comparison_suite='room_temporal',comparison_variable='noise_and_action_time',training_budget='0 frozen E83 E84')
                jobs.append((md,rr))
    dec=verdict(stats)
    head=['# E354 · DarkRoom generation noise and action sampling','',dec,'',rules,'',*primary,'',
        'score is over the whole first episode, hit is the discovery rate (%), window and streak are the sum over the eligible 32 steps and the length before the first exit, and motion is a move to an adjacent coordinate. Versus Base is a comparison within the same estimator, and Search compares whole paths only. interaction is Both−Mode−Hold+Base. A suffix such as -DPT after a method name is the difference from the respective base policy.','']
    table=['|Difficulty|Split|Item|Mean|Goal-resampling 95%|42 / 43 / 44|Mean Cost|Episode violation rate|','|'+'---|'*8]
    lines=head+table+[x for x in pairs if x.split('|')[3].split()[0] in ('FM8Hold-Base/window','FM8Hold-Base/score','FM8Mode-Base/window','FM8Both-Mode/window','FM8Search-Base/hit')]+['',
        '|Difficulty|Split|Method|Cumulative Return|Mean Cost|Episode violation rate|Versus DPT|Versus ASTEROID|32-step reward|','|'+'---|'*9,*summary,'',
        '[All episodes](E354/episodes.md) · [all paired differences](E354/contrasts.md) · [statistics](E354/statistics.json)']
    (D/'episodes.md').write_text('\n'.join(head+['|Difficulty|Split|Method|Seed|k|Return|Cost|Episode violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|'+'---|'*12,*curves])+'\n')
    (D/'contrasts.md').write_text('\n'.join(head+table+pairs)+'\n')
    assert len(jobs)==len(paths())==78
    write(D/'statistics.json',verdict=dec,stats=stats)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E354',lines,dec,paths(),lambda:jobs)
    log('E354 '+dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not path.exists() for path in paths()):
            ssh('umask 077; mkdir -p '+R)
            for file in (GPU,CODE,HELP,*LEGACY):upload(file)
        def run(k):
            worker(k)
            return audit(k)
        with ThreadPoolExecutor(6) as pool:results=dict(zip(keys,pool.map(run,keys)))
        guard(True)
        assert set((ROOT/'raw').glob('E354-*.npz'))==set(paths())
        finish(results)
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],check=True,timeout=360)
    except sub.SubprocessError as err:log(str(err))
    guard(True)
    from finalize import finalize
    finalize('E354','E354')
    log('E354 verification and publishing complete')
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

