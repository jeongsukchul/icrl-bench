"""E353. Two natural collectors at the first consecutive reward pair."""
import json
from functools import lru_cache
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,SPEC,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
from persistence_rules import MOVES,KINDS,ARMS,DONORS,replay,trigger,measures,verdict
D=out(353)
PLAN=REPO/'research/protocols/20261222_room_persistence.md'
GPU=P/'persistence_gpu.py'
HELP=P/'persistence_rules.py'
CODE=P/'prefix_model.py'
R='icrl_room_353'
TASK={10:'Easy',20:'Hard'}
FILES=(*KINDS,'FitPoint','FitGaussian','FitFM')
keys=list(itertools.product((20,10),SEEDS))
eq=np.testing.assert_array_equal
def es(d,s):return 2039800353+100*d+s
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E353-{d}-{s}'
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
    return dict(experiment_id='E353',baseline='DPT within collector',comparison_suite='room_persistence',comparison_variable='continuation_policy_by_collector',
        methods=list(ARMS),seeds=list(SEEDS),eval_seed=[es(*k)+10000*j for k in keys for j in range(3)],attempts=1,tags=['E353','icrl-comparison','room-persistence'],
        training_budget='0 frozen E83 E84',evaluation_protocol='K1 complete public prefix, ASTEROID or FM8 until two rewards, ID origin OOD uniform, Hard 80 Easy 20 x 48 paths',
        primary='Hard OOD A-F 32-step reward and uninterrupted streak in each collector',min_gap=4,min_count=30,min_goals=20,expected=60,
        template='curves, paths, paired intervals and runs',trigger='60 verified files',files={str(f.relative_to(REPO)):digest(f) for f in fs})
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
    with (ROOT/'logs'/f'E353-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in ([True,False] if d==20 else [False,True]):
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu persistence_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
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
    log(f'E353 {TASK[d]} s{s} 10 arms complete')
def audit(k):
    d,s=k
    b=make(d,s)
    data={}
    for m in ARMS:
        with np.load(dst(d,s,m)) as z:
            assert z['signature']==digest(inp(d,s)) and z['method']==m and z['dim']==d and z['seed']==s and z['eval_seed']==es(d,s)
            assert (z['target']=='a6000' and int(z['device']) in (1,2,3)) or (z['target']=='v100' and int(z['device']) in (0,1,2,4,5,6,7))
            for key in ('world','starts'):eq(z[key],b[key])
            a,r=z['actions'],z['reward']
        assert a.shape==r.shape==(*b['starts'].shape[:-1],10*d) and a.dtype==np.uint8 and a.max()<=4 and r.dtype==bool
        donor=m[0]+DONORS[m[0]]
        if m!=donor:
            fixed=replay(*data[donor])
            eq(a[fixed>=0],fixed[fixed>=0])
        x=b['starts']
        for t in range(d*10):
            x=(x+MOVES[a[...,t]]).clip(0,d-1)
            eq((x==b['world'][None,:,None]).all(-1),r[...,t])
        data[m]=a,r
    out={}
    for p,collector in DONORS.items():
        r=data[p+collector][1]
        start=trigger(r)
        out[p+'eligible']=start<=10*d-32
        out[p+'hit']=r.any(-1)*1.
        out[p+'twice']=(r[...,1:]&r[...,:-1]).any(-1)*1.
        for k in KINDS:
            name=p+k
            rw=data[name][1]
            eq(trigger(rw),start)
            w=np.take_along_axis(rw,np.minimum(start[...,None]+np.arange(32),10*d-1),-1)
            vals=measures(w)
            eq(vals['window'],vals['streak']+vals['recovered'])
            assert (vals['reentry']<=vals['recovered']).all()
            vals['score']=rw.sum(-1,dtype=float)
            for key,u in vals.items():out[name+'/'+key]=u
    return out

def summarize(v,d):
    mask=v['Aeligible']
    n=mask.shape[1]
    ix=np.random.default_rng([2039810353,d]).integers(n,size=(10000,n))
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
    for p in DONORS:
        keep=v[p+'eligible']
        cond=calc(keep)
        q[p+'counts']=keep.sum((1,2)).tolist()
        q[p+'goals']=int(keep.any((0,2)).sum())
        for key in ('hit','twice'):q[p+key]=full(v[p+key])
        for kind in KINDS:
            name=p+kind
            for metric in ('window','streak','exit','back','reentry','recovered','score'):
                stat=full if metric=='score' else cond
                x=v[name+'/'+metric]
                q[name+'/'+metric]=stat(x)
                for base in KINDS:
                    if kind==base and base not in KINDS[:2]:continue
                    q[name+'-'+base+'/'+metric]=stat(x-v[p+base+'/'+metric])
    return q

def finish(results):
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    stats={};jobs=[];curves=[];pairs=[];summary=[];primary=[]
    for d,case in TASK.items():
        stats[case]={}
        for j,sp in enumerate(SPLITS):
            v={k:np.stack([results[d,s][k][j] for s in SEEDS]) for k in results[d,SEEDS[0]]}
            q=stats[case][sp]=summarize(v,d)
            for p in DONORS:
                primary.append(f"{case} {sp} {p} valid paths {q[p+'counts']}, {q[p+'goals']} valid goals")
            for k,t in q.items():
                if k[1:] in ('counts','goals'):continue
                row=f"|{case}|{sp}|{k} [mixed · includes heuristic]|"
                if t is None:row+='[unverified]|—|—|—|—|'
                else:row+=f"{t['mean']:.6f}|[{t['lo']:.6f}, {t['hi']:.6f}]|"+' / '.join(f'{x:.6f}' for x in t['seeds'])+'|—|—|'
                pairs.append(row)
            for m in ARMS:
                val=q[m+'/score']
                win=q[m+'/window']
                score=val['mean']
                summary.append(f"|{case}|{sp}|{m} [mixed · includes heuristic]|{score:.6f}|—|—|"+'|'.join(f"{q[m+'-'+base+'/score']['mean']:+.6f}" for base in KINDS[:2])+'|'+(f"{win['mean']:.6f}" if win else '[unverified]')+'|')
                for s,y in zip([*SEEDS,'mean'],[*val['seeds'],score]):
                    curves.append(f'|{case}|{sp}|{m} [mixed · includes heuristic]|{s}|1|{y:.6f}|—|—|{y:.6f}|—|—|—|')
        for m in ARMS:
            for j,s in enumerate(SEEDS):
                row=dict(episode=1)
                for sp,q in stats[case].items():
                    row[sp+'/episode']=1
                    row[sp+'/eligible']=q[m[0]+'counts'][j]
                    row[sp+'/return']=row[sp+'/cumulative_return']=q[m+'/score']['seeds'][j]
                    for k,t in q.items():
                        if not isinstance(t,dict):continue
                        if k.startswith((m+'/',m+'-')):
                            row[sp+'/'+k[len(m):].lstrip('/').replace('-','vs_',1)]=t['seeds'][j]
                        elif k in (m[0]+'hit',m[0]+'twice'):
                            row[sp+'/collector_'+k[1:]]=t['seeds'][j]
                md,rr=package('E353','DarkRoom persistence',case+'-'+m[0]+'DPT',case+'-'+m,s,[row],eval_seed=es(d,s),block_seeds=[es(d,s)+10000*h for h in range(3)],collector=DONORS[m[0]],K=1,H=d*10,
                    retained_history=True,trials_per_split=len(make(d,s)['world'])*48,rules=rules)
                md['job_type']='eval'
                md['config'].update(comparison_suite='room_persistence',comparison_variable='continuation_policy_by_collector',training_budget='0 frozen E83 E84')
                jobs.append((md,rr))
    dec=verdict(stats)
    head=['# E353 · DarkRoom retention and return after consecutive rewards','',dec,'',rules,'',*primary,'',
        'The first letter A·F of a name is the collector, and the following name the policy after handoff. The two policies of a contrast use the same collector. score is over all episodes, and hit and twice are the discovery and consecutive-success shares of the collector. window is the sum over the eligible 32 steps, streak the length before the first exit, exit the exit share, back the share of returns after exit, reentry the consecutive length of the first return, and recovered the reward sum after the return. Shares are 0~1, and back, reentry, recovered count no-exit·no-return as 0.','']
    table=['|Difficulty|Split|Item|Mean|Goal-resampling 95%|42 / 43 / 44|Mean Cost|Episode violation rate|','|'+'---|'*8]
    lines=head+table+[x for x in pairs if x.split('|')[3].split()[0][1:] in ('ASTEROID-FM8/window','ASTEROID-FM8/streak')]+['',
        '|Difficulty|Split|Method|Cumulative Return|Mean Cost|Episode violation rate|Versus DPT|Versus ASTEROID|32-step reward|','|'+'---|'*9,*summary,'',
        '[All episodes](E353/episodes.md) · [all paired differences](E353/contrasts.md) · [statistics](E353/statistics.json)']
    (D/'episodes.md').write_text('\n'.join(head+['|Difficulty|Split|Method|Seed|k|Return|Cost|Episode violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|'+'---|'*12,*curves])+'\n')
    (D/'contrasts.md').write_text('\n'.join(head+table+pairs)+'\n')
    assert len(jobs)==len(paths())==60
    write(D/'statistics.json',verdict=dec,stats=stats)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E353',lines,dec,paths(),lambda:jobs)
    log('E353 '+dec)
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
        assert set((ROOT/'raw').glob('E353-*.npz'))==set(paths())
        finish(results)
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],check=True,timeout=360)
    except sub.SubprocessError as err:log(str(err))
    guard(True)
    from finalize import finalize
    finalize('E353','E353')
    log('E353 verification and publishing complete')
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

