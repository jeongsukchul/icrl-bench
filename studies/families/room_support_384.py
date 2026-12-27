"""E384. Compare ranked and randomized tails."""
import json
from functools import lru_cache
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,SPEC,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
from support_rules_384 import MOVES,KINDS,ARMS,MODES,replay,verdict,PRIMARY
D=out(384)
PLAN=REPO/'research/protocols/20261224_room_support.md'
GPU=P/'support_gpu_384.py'
HELP=P/'support_rules_384.py'
CODE=P/'prefix_model.py'
R='icrl_room_384'
TASK={10:'Easy',20:'Hard'}
FILES=(*KINDS,'FitPoint','FitGaussian','FitFM')
keys=list(itertools.product((20,10),SEEDS))
eq=np.testing.assert_array_equal
def es(d,s):return 2042000384+100*d+s
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E384-{d}-{s}'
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
    starts=np.zeros((2,len(g),32,2),np.int32)
    starts[1]=np.random.default_rng(es(d,s)).integers(d,size=starts[1].shape)
    return dict(world=g.astype(np.int32),starts=starts)
def bank(d,s):
    return dict(dim=d,seed=s,eval_seed=es(d,s),**make(d,s),modelcode=digest(CODE),helper=digest(HELP),protocol=digest(PLAN),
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
    return dict(experiment_id='E384',baseline='DPTRank',comparison_suite='room_support',comparison_variable='conditional_tail',
        methods=list(ARMS),seeds=list(SEEDS),eval_seed=[es(*k)+10000*j for k in keys for j in range(2)],attempts=1,tags=['E384','icrl-comparison','room-support'],
        training_budget='0 frozen E83 E84',evaluation_protocol='K1 complete public prefix, self rollout, ID origin OOD uniform, Hard 80 Easy 20 x 32 paths',
        primary='Hard OOD FM8Rank - FM8Tail return and discovery, ID preservation',min_gap=1,min_discovery_pp=2,expected=66,
        template='curves, paths, paired intervals and runs',trigger='66 verified files',files={str(f.relative_to(REPO)):digest(f) for f in fs})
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
    with (ROOT/'logs'/f'E384-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in [d==20]:
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu support_gpu_384.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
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
    log(f'E384 {TASK[d]} s{s} 11 arms complete')
def audit(k):
    d,s=k
    b=make(d,s)
    out={};proof=None;versions={}
    for m,(kind,mode) in ARMS.items():
        with np.load(dst(d,s,m)) as z:
            assert z['signature']==digest(inp(d,s)) and z['method']==m and z['dim']==d and z['seed']==s and z['eval_seed']==es(d,s)
            assert (z['target']=='a6000' and int(z['device']) in (1,2,3)) or (z['target']=='v100' and int(z['device']) in (0,1,2,4,5,6,7))
            for key in ('world','starts'):eq(z[key],b[key])
            if proof is None:proof=z['proof'].item()
            assert len(proof)==64 and z['proof']==proof
            version=z['compiled'].item()
            assert versions.setdefault(kind,version)==version
            f=D/(inp(d,s).stem+'-'+kind+'-'+version+'.xla')
            if not f.exists() and z['target']=='a6000':
                sync(HOST+':'+R+'/'+f.name,str(f))
            assert digest(f)==version
            a,r,c,index=z['actions'],z['reward'],z['candidates'],z['index']
            raw=z['raw']
        for x in (raw,c):
            assert x.shape==a.shape+(3,) and (x<5).all() and (np.diff(np.sort(x.astype(int),-1),axis=-1)>0).all()
        eq(raw[...,0],c[...,0])
        if not mode:eq(raw,c)
        assert a.shape==r.shape==(*b['starts'].shape[:-1],10*d) and a.dtype==np.uint8 and a.max()<=4 and r.dtype==bool
        counts=replay(d,b['starts'],b['world'],a,r,c,index,mode)
        if mode!=1:refs=[]
        for ref,rc in refs:
            diff=a!=ref
            before=(diff.cumsum(-1)-diff)==0
            eq(raw[before],rc[before])
            out[m+'/divergence']=100.*diff.any(-1)
            if kind=='Uniform':eq(raw,rc)
        refs.append((a,raw))
        out[m+'/score']=r.sum(-1,dtype=float)
        out[m+'/hit']=100.*r.any(-1)
        out[m+'/available']=counts.astype(float)
        out[m+'/changed']=((index!=0)&(index!=8)).sum(-1,dtype=float)
    return out

def summarize(v,d):
    n=v['DPTRank/score'].shape[1]
    ix=np.random.default_rng([2042010384,d]).integers(n,size=(10000,n))
    q={}
    def stat(k,x):
        seeds=x.mean((1,2))
        lo,hi=np.percentile(x.mean((0,2))[ix].mean(1),[2.5,97.5])
        q[k]=dict(mean=float(seeds.mean()),lo=float(lo),hi=float(hi),seeds=seeds.tolist())
    for k,x in v.items():
        stat(k,x)
        m,metric=k.split('/')
        if metric in ('score','hit'):
            controls=list(ARMS)
            for ctrl in dict.fromkeys(controls):
                stat(m+'-'+ctrl+'/'+metric,x-v[ctrl+'/'+metric])
    return q
def label(name):
    return '[heuristic]' if all(x.startswith('Uniform') for x in name.split('/')[0].split('-')) else '[mixed · includes heuristic]'
def finish(results):
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    stats={};jobs=[];curves=[];pairs=[];summary=[];primary=[]
    for d,case in TASK.items():
        stats[case]={}
        for j,sp in enumerate(SPLITS):
            v={k:np.stack([results[d,s][k][j] for s in SEEDS]) for k in results[d,SEEDS[0]]}
            q=stats[case][sp]=summarize(v,d)
            for k,t in q.items():
        
                row=f"|{case}|{sp}|{k} {label(k)}|"
                if t is None:row+='[unverified]|—|—|—|—|'
                else:row+=f"{t['mean']:.6f}|[{t['lo']:.6f}, {t['hi']:.6f}]|"+' / '.join(f'{x:.6f}' for x in t['seeds'])+'|—|—|'
                pairs.append(row)
            for m in ARMS:
                val=q[m+'/score']
                win=q[m+'/hit']
                score=val['mean']
                summary.append(f"|{case}|{sp}|{m} {label(m)}|{score:.6f}|—|—|"+'|'.join(f"{q[m+'-'+base+'/score']['mean']:+.6f}" for base in ('DPTRank','ASTEROIDRank'))+'|'+(f"{win['mean']:.6f}" if win else '[unverified]')+'|')
                for s,y in zip([*SEEDS,'mean'],[*val['seeds'],score]):
                    curves.append(f'|{case}|{sp}|{m} {label(m)}|{s}|1|{y:.6f}|—|—|{y:.6f}|—|—|—|')
        for m in ARMS:
            for j,s in enumerate(SEEDS):
                row=dict(episode=1)
                for sp,q in stats[case].items():
                    row[sp+'/episode']=1
                    row[sp+'/return']=row[sp+'/cumulative_return']=q[m+'/score']['seeds'][j]
                    for k,t in q.items():
                        if not isinstance(t,dict):continue
                        if k.startswith((m+'/',m+'-')):
                            row[sp+'/'+k[len(m):].lstrip('/').replace('-','vs_',1)]=t['seeds'][j]
                md,rr=package('E384','DarkRoom support',case+'-DPTRank',case+'-'+m,s,[row],eval_seed=es(d,s),block_seeds=[es(d,s)+10000*h for h in range(2)],intervention=MODES[ARMS[m][1]],K=1,H=d*10,
                    retained_history=True,trials_per_split=len(make(d,s)['world'])*32,rules=rules)
                md['job_type']='eval'
                md['config'].update(comparison_suite='room_support',comparison_variable='conditional_tail',training_budget='0 frozen E83 E84')
                jobs.append((md,rr))
    dec=verdict(stats)
    head=['# E384 · DarkRoom value of follow-up proposals at the same number of commands','',dec,'',rules,'',*primary,'',
        'score is over all episodes, hit is the discovery rate (%), divergence is the share of paths (%) where the first action diverged from Rank of the same model, available is the number of steps before discovery where a non-returning unvisited move is among the candidates, and changed is the number of times something other than the first candidate was chosen before discovery. Discovery-rate differences are in %p. Cost and violation rate are undefined.','']
    table=['|Difficulty|Split|Item|Mean|Goal-resampling 95%|42 / 43 / 44|Mean Cost|Episode violation rate|','|'+'---|'*8]
    lines=head+table+[x for x in pairs if x.split('|')[3].split()[0] in (PRIMARY+'/score',PRIMARY+'/hit')]+['',
        '|Difficulty|Split|Method|Cumulative Return|Mean Cost|Episode violation rate|Versus DPTRank|Versus ASTEROIDRank|Discovery rate (%)|','|'+'---|'*9,*summary,'',
        '[All episodes](E384/episodes.md) · [all paired differences](E384/contrasts.md) · [statistics](E384/statistics.json)']
    (D/'episodes.md').write_text('\n'.join(head+['|Difficulty|Split|Method|Seed|k|Return|Cost|Episode violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|'+'---|'*12,*curves])+'\n')
    (D/'contrasts.md').write_text('\n'.join(head+table+pairs)+'\n')
    assert len(jobs)==len(paths())==66
    write(D/'statistics.json',verdict=dec,stats=stats)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E384',lines,dec,paths(),lambda:jobs)
    log('E384 '+dec)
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
        assert set((ROOT/'raw').glob('E384-*.npz'))==set(paths())
        finish(results)
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],check=True,timeout=360)
    except sub.SubprocessError as err:log(str(err))
    guard(True)
    from finalize import finalize
    finalize('E384','E384')
    log('E384 verification and publishing complete')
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

