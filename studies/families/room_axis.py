"""E369. Frozen query diagnostic on common histories."""
import json
from functools import lru_cache
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,SPEC,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
from axis_rules import MOVES,KINDS,N,histories,scores,verdict
ARMS=KINDS+('Uniform','Balanced')
D=out(369)
PLAN=REPO/'research/protocols/20261223_room_axis.md'
GPU=P/'axis_gpu.py'
HELP=P/'axis_rules.py'
CODE=P/'prefix_model.py'
R='icrl_room_369'
TASK={10:'Easy',20:'Hard'}
FILES=(*KINDS,'FitPoint','FitGaussian','FitFM')
keys=list(itertools.product((20,10),SEEDS))
eq=np.testing.assert_array_equal
def es(d,s):return 2040510369+100*d+s
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E369-{d}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def paths():return [dst(d,s,m) for d,s in keys for m in KINDS]
def model(d,s,m):return modeldir(83 if d==20 else 84,s)/(m+'Full.msgpack')
@lru_cache(None)
def make(d,s):return histories(d)
def bank(d,s):
    return dict(dim=d,seed=s,eval_seed=es(d,s),**make(d,s),modelcode=digest(CODE),helper=digest(HELP),protocol=digest(PLAN),
        **{m:np.frombuffer(model(d,s,m).read_bytes(),np.uint8) for m in FILES})
def meta():
    fs=[Path(__file__),PLAN,SPEC,GPU,HELP,CODE,P/'prefix_world.py',P/'shape_publish.py',P/'public_options.py']
    for d,s in keys:
        fs.append(inp(d,s))
        for m in FILES:
            f=model(d,s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(SPEC)
            fs.extend((f,f.with_suffix('.json')))
    return dict(experiment_id='E369',baseline='DPT',comparison_suite='room_axis',comparison_variable='axis_alignment',
        methods=list(ARMS),seeds=list(SEEDS),eval_seed=[es(*k) for k in keys],attempts=1,tags=['E369','icrl-comparison','darkroom-axis'],
        training_budget='0 frozen E83 E84',evaluation_protocol='offline, K1 full H/2 prefix, ID origin OOD uniform, 2048 histories/split, no targets',
        primary='Hard OOD FM8 aligned minus native and output, ID preservation',min_gap=2,expected=30,
        template='conditional probabilities, paired intervals, runs',trigger='30 files verified, 42 diagnostic jobs',files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')
def upload(f):
    sync(str(f),HOST+':'+R+'/'+f.name)
    assert ssh('cd '+R+' && sha256sum '+f.name).split()[0]==digest(f)
def worker(k):
    d,s=k
    guard()
    if all(dst(d,s,m).exists() for m in KINDS):return
    src=inp(d,s)
    sig=digest(src)
    uploaded=False
    with (ROOT/'logs'/f'E369-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in [d==20 and s in (43,44)]:
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu axis_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
                else:args=[sys.executable,'-Bu',str(GPU),str(src),str(dest(d,s)),sig,'v100']
                v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
                if v.returncode!=75:break
            if v.returncode!=75:break
            time.sleep(8)
        v.check_returncode()
    if rem:
        for m in KINDS:
            f=dst(d,s,m)
            if f.exists():continue
            sha=ssh('cd '+R+' && sha256sum '+f.name).split()[0]
            tmp=f.with_suffix('.incoming')
            sync(HOST+':'+R+'/'+f.name,str(tmp))
            assert digest(tmp)==sha and not f.exists()
            tmp.replace(f)
    log(f'E369 {TASK[d]} s{s} 5 models complete')
def audit(k):
    d,s=k
    b=make(d,s)
    result={};proof=None
    with np.load(inp(d,s)) as data:
        for name,x in b.items():eq(data[name],x)
    for m in ARMS:
        logits=np.zeros((2,N,3,5))
        if m in KINDS:
            with np.load(dst(d,s,m)) as z:
                assert z['signature']==digest(inp(d,s)) and z['method']==m and z['dim']==d and z['seed']==s and z['eval_seed']==es(d,s)
                assert (z['target']=='a6000' and int(z['device']) in (1,2,3)) or (z['target']=='v100' and int(z['device']) in (0,1,2,4,5,6,7))
                if proof is None:proof=z['proof'].item()
                assert len(proof)==64 and z['proof']==proof
                version=z['compiled'].item()
                f=D/(inp(d,s).stem+'-'+m+'-'+version+'.xla')
                if not f.exists() and z['target']=='a6000':sync(HOST+':'+R+'/'+f.name,str(f))
                assert digest(f)==version
                logits=z['logits']
                assert logits.shape==(2,N,3,5) and np.isfinite(logits).all()
        if m in ('Gaussian8','FM8'):
            assert np.any(logits[:,:,0]!=logits[:,:,1])
        else:
            eq(logits[:,:,0],logits[:,:,1])
        if m in KINDS:assert np.any(logits[:,:,1]!=logits[:,:,2])
        for name,x in scores(logits,b['pos'],d,m).items():result[m+'/'+name]=x
    return result

def summarize(v,d,j):
    rng=np.random.default_rng([2040520369,d,j])
    q={}
    values=dict(v)
    for m,n in itertools.permutations(ARMS,2):
        for key in ('native','output','aligned'):
            values[m+'-'+n+'/'+key]=v[m+'/'+key]-v[n+'/'+key]
    x=np.stack(list(values.values()))
    seeds=x.mean(-1)
    means=x.mean(1)
    chunks=[]
    for _ in range(100):
        ix=rng.integers(N,size=(100,N))
        w=np.stack([np.bincount(row,minlength=N) for row in ix])/N
        chunks.append(means@w.T)
    lo,hi=np.percentile(np.hstack(chunks),[2.5,97.5],axis=1)
    for name,a,l,h in zip(values,seeds,lo,hi):
        q[name]=dict(mean=float(a.mean()),lo=float(l),hi=float(h),seeds=a.tolist())
    return q

def finish(results):
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    stats={};jobs=[]
    pairs=['|Difficulty|Split|Contrast·metric|Mean|95% interval|42 / 43 / 44|','|---|---|---|---|---|---|']
    summary=['|Difficulty|Split|Method|Native %|Output %|Aligned %|gain %p|match %p|Versus DPT %p|Versus ASTEROID %p|','|---|---|---|---|---|---|---|---|---|---|']
    for d,case in TASK.items():
        stats[case]={}
        for j,sp in enumerate(SPLITS):
            v={k:np.stack([results[d,s][k][j] for s in SEEDS]) for k in results[d,SEEDS[0]]}
            q=stats[case][sp]=summarize(v,d,j)
            for k,t in q.items():
                pairs.append(f"|{case}|{sp}|{k}|{t['mean']:.4f}|[{t['lo']:.4f}, {t['hi']:.4f}]|"+' / '.join(f"{x:.4f}" for x in t['seeds'])+'|')
            for m in ARMS:
                vals=[q[m+'/'+name]['mean'] for name in ('native','output','aligned','gain','match')]
                vals.extend(vals[2]-q[ref+'/aligned']['mean'] for ref in ('DPT','ASTEROID'))
                tag='[mixed · includes heuristic]' if m in KINDS else '[heuristic]'
                summary.append(f'|{case}|{sp}|{m} {tag}|'+''.join(f'{x:.4f}|' for x in vals))
        for m in ARMS:
            for j,s in enumerate(SEEDS):
                row=dict(query=1)
                for sp,q in stats[case].items():
                    for k,t in q.items():
                        if k.startswith((m+'/',m+'-')):
                            row[sp+'/'+k[len(m):].lstrip('/').replace('-','vs_',1)]=t['seeds'][j]
                md,rr=package('E369','DarkRoom axis',case+'-DPT',case+'-'+m,s,[row],eval_seed=es(d,s),
                    K=1,H=d*10,retained_history=True,histories_per_split=N,rules=rules)
                md['config'].update(comparison_suite='room_axis',comparison_variable='axis_alignment',training_budget='0 frozen E83 E84')
                jobs.append((md,rr))
    dec=verdict(stats)
    head=['# E369 · DarkRoom axis swap and command swap of the public history','',dec,'',rules,'',
          'Differences versus DPT and ASTEROID are relative to the Aligned column of each method.','']
    selected=[x for x in pairs if x.split('|')[3] in ('FM8/gain','FM8/match','FM8-Uniform/aligned','FM8-Point/aligned','FM8-Balanced/aligned')]
    lines=head+pairs[:2]+selected+['',*summary,'','[All paired contrasts](E369/contrasts.md) · [statistics](E369/statistics.json)']
    (D/'contrasts.md').write_text('\n'.join(head+pairs)+'\n')
    assert len(jobs)==42 and len(paths())==30
    write(D/'statistics.json',verdict=dec,stats=stats)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E369',lines,dec,paths(),lambda:jobs)
    log('E369 '+dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not path.exists() for path in paths()):
            ssh('umask 077; mkdir -p '+R)
            for file in (GPU,CODE,HELP):upload(file)
        def run(k):
            worker(k)
            return audit(k)
        with ThreadPoolExecutor(6) as pool:results=dict(zip(keys,pool.map(run,keys)))
        guard(True)
        assert set((ROOT/'raw').glob('E369-*.npz'))==set(paths())
        finish(results)
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],check=True,timeout=360)
    except sub.SubprocessError as err:log(str(err))
    guard(True)
    from finalize import finalize
    finalize('E369','E369')
    log('E369 verification and publishing complete')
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

