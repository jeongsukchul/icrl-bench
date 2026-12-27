"""E342. Distinguish usable information acquired from score earned by a frozen policy."""
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from shape_publish import report,package
from alchemy_bound import codes
from alchemy_twins import SS,modeldir,training
from public_options import HOST,SSH,sync,ssh
from recovery_gpu import BASE,ARMS,N,G,B,arms,sources,flat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import itertools,time,json,os,sys,fcntl,subprocess as sub,traceback,tempfile,ctypes as ct
D=out(342)
GPU=P/'recovery_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_alchemy_342'
PLAN=REPO/'research/protocols/20261222_alchemy_recovery.md'
SEEDS=(2038710000,2038720000)
ES,BS=2038740000,2038750000
keys=list(itertools.product((1,0),SS))
cells=list(itertools.product(SPLITS,range(G)))
eq=np.testing.assert_array_equal
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E342-{SPLITS[d]}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def cell(sp,i):return raw(342,i,'Plan',sp)
def paths():return [dst(d,s,m) for d,s in keys for m in BASE]+[cell(*c) for c in cells]
def model(s,m):return modeldir(209,s)/(m+'.msgpack')
def log(msg):
    line=time.strftime('%F %T KST | E342 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f: print(line,file=f)
    print(line,flush=True)
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    fs=[Path(__file__),PLAN,GPU,CODE,training(209),P/'shape_publish.py',P/'public_options.py',P/'alchemy_bound.py',
        P/'fullset_plan.cpp',P/'fullset_audit.cpp',P/'official_bank.py',P/'official_env.py',P/'parity_run.py',
        P/'alchemy_twins.py',P/'fixed_trial.py',v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    for d,s in keys:
        fs.extend([inp(d,s),D/(SPLITS[d]+'.npz')])
        for m in BASE:
            f=model(s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(training(209))
            fs.extend([f,f.with_suffix('.json')])
    return dict(experiment_id='E342',baseline='Wrong',comparison_suite='alchemy_recovery',
        comparison_variable='public_history_48',methods=BASE,arms={m:arms(m) for m in BASE},seeds=SS,
        eval_seed=[ES,ES+1],world_starts=SEEDS,permutation_seed=2038730000,bootstrap_seed=BS,
        K=10,H=20,groups=G,trials_per_split=B,retained_history=True,attempt=1,protocol=digest(PLAN),
        training_budget='E209 frozen 0 updates',tags=['E342','alchemy-recovery','icrl-comparison'],
        primary='OOD FM Same minus Wrong conditional on Keep minus Reset and Same minus Own',
        threshold=.5,expected=len(paths()),trigger='42 trace bundles and 128 adaptive tables',
        evaluation_protocol='48 signed mappings, paired trial 10, nine trials of public feedback',
        template='paired intervals, planner values, curves and local runs',files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(342):raise SystemExit(8)
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)
def prepare():
    from official_bank import native,tables,al
    cs=al.possible_constraints()
    graph=al.graph_distr
    weights=graph(cs)
    al.possible_constraints=lambda:cs
    al.graph_distr=lambda x:weights if x is cs else graph(x)
    for d,sp in enumerate(SPLITS):
        level='rotation_and_'+('bottleneck3' if d else 'random_bottleneck')
        records=[]
        for i in range(G):
            guard()
            source=SEEDS[d]+2*i
            a,b=[tables(native(level,source+j)) for j in range(2)]
            z,m=codes(a)
            order=np.random.default_rng(2038730000+1000*d+i).permutation(N)
            assert len(np.unique(a['obs'][:8],axis=0))==8
            row=dict(world=z[order],moves=m[order],obs=a['obs'],pay=a['pay'],order=order,source=source)
            for name in ('stones','pots'):
                row[name]=np.stack([a[name][:9],b[name][:9]])[None]
                row['end_'+name]=a[name][None,None,9]
            records.append(row)
        bank={k:np.stack([r[k] for r in records]) for k in records[0]}
        file=D/(sp+'.npz')
        write(file,**bank)
        for s in SS:
            write(inp(d,s),**bank,seed=s,split=sp,eval_seed=ES+d,modelcode=digest(CODE),protocol=digest(PLAN),
                bank=digest(file),**{m:np.frombuffer(model(s,m).read_bytes(),np.uint8) for m in BASE})
def upload(f):
    sync(str(f),HOST+':'+R+'/'+f.name)
    assert ssh('cd '+R+' && sha256sum '+f.name).split()[0]==digest(f)
def worker(k):
    d,s=k
    guard()
    if all(dst(d,s,m).exists() for m in BASE):return
    src=inp(d,s)
    sig=digest(src)
    uploaded=False
    with (ROOT/'logs'/f'E342-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in ([True,False] if d==1 else [False,True]):
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu recovery_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
                else:args=[sys.executable,'-Bu',str(GPU),str(src),str(dest(d,s)),sig,'v100']
                v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
                if v.returncode!=75:break
            if v.returncode!=75:break
            time.sleep(8)
        v.check_returncode()
    if rem:
        for m in BASE:
            f=dst(d,s,m)
            if f.exists():continue
            sha=ssh('cd '+R+' && sha256sum '+f.name).split()[0]
            tmp=f.with_suffix('.incoming')
            sync(HOST+':'+R+'/'+f.name,str(tmp))
            assert digest(tmp)==sha and not f.exists()
            tmp.replace(f)
    log(f'E342 {SPLITS[d]} s{s} 7 methods complete')
def replay(w,a,reward):
    x=w['stones'].copy()
    pots=w['pots'].copy()
    assert a.shape==reward.shape==(*x.shape[:2],20) and np.isin(a,np.arange(40)).all()
    expected=np.zeros_like(a)
    for t in range(20):
        i,k=np.where(a[:,:,t]>0)
        h,c=np.divmod(a[i,k,t]-1,13)
        stone=x[i,k,h]
        assert (stone<8).all()
        d=c>0
        col=pots[i[d],k[d],c[d]-1]
        assert (col>=0).all()
        x[i[d],k[d],h[d]]=w['moves'][i[d],stone[d],col]
        pots[i[d],k[d],c[d]-1]=-1
        x[i[~d],k[~d],h[~d]]=8
        expected[i[~d],k[~d],t]=w['pay'][i[~d],stone[~d]]
    np.testing.assert_array_equal(reward,expected)
def inspect(r,w,s,m,sp):
    assert r["signature"]==digest(inp(SPLITS.index(sp),s))
    assert r["target"] in ("v100","a6000") and int(r["device"]) in ((3,1,2) if r["target"]=="a6000" else (0,2,4,7,1,5,6))
    assert (r['seed'],r['method'],r['split'],r['eval_seed'])==(s,m,sp,ES+SPLITS.index(sp))
    assert r['protocol']==digest(PLAN) and r['bank']==digest(D/(sp+'.npz'))
    np.testing.assert_array_equal(r['world'],w['world'])
    replay(flat(w,False),r['action'],r['reward'])
    np.testing.assert_array_equal(r['action'][::2,0,0],r['action'][1::2,0,0])
    end=flat(w,True)
    first=r['reward'][sources('Own')[0]].sum(2)
    traces={}
    for arm in arms(m):
        src,alt,empty=sources(arm)
        np.testing.assert_array_equal(r[arm+'_source'],np.stack((src,alt)))
        eq(src//(2*N),np.arange(B)//N)
        replay(end,r[arm+'_action'][:,None],r[arm+'_reward'][:,None])
        traces[arm]=np.column_stack((first,r[arm+'_reward'].sum(1)))
    np.testing.assert_array_equal(r['Same_action'][::2,0],r['Wrong_action'][1::2,0])
    np.testing.assert_array_equal(r['Same_action'][1::2,0],r['Wrong_action'][::2,0])
    np.testing.assert_array_equal(r['Empty_action'][::2,0],r['Empty_action'][1::2,0])
    empty=r['Empty_action'][:,0].reshape(G,N)
    eq(empty,np.repeat(empty[:,:1],N,axis=1))
    return traces,partition(w,r['action'][sources('Same')[0]])

def decision(st):
    v=st['OOD']['FM/keep_gain']
    if v['hi']<.5:return 'below threshold · collection value of the FM history is under the practical threshold'
    if not (v['mean']>=.5 and v['lo']>0 and min(v['seeds'])>0 and st['ID']['FM/keep_gain']['mean']>0):
        return 'on hold · collection value of the FM history uncertain'
    a=st['OOD']['FM/Same-Wrong']
    n=st['OOD']['FM/Same-Own']
    if abs(n['mean'])>.5 or not n['lo']<=0<=n['hi']:return 'on hold · history-swap control under the same rule not passed'
    if a['hi']<.5:return 'below threshold · FM rule-consistency effect under the practical size'
    if a['mean']>=.5 and a['lo']>0 and min(a['seeds'])>0 and st['ID']['FM/Same-Wrong']['mean']>0:
        if st['OOD']['FM/Same-Empty']['lo']>0:return 'rule-consistency effect and gain from history itself: candidate'
        return 'rule-consistency effect candidate · gain from history itself on hold'
    return 'on hold · FM rule-consistency effect uncertain'

def partition(w,a):
    x=np.repeat(w['stones'][:,0,1],N,axis=0)
    pots=np.repeat(w['pots'][:,0,1],N,axis=0)
    ok=np.ones((B,N),bool)
    for t in range(19):
        i,k=np.where(a[:,:,t]>0)
        h,c=np.divmod(a[i,k,t]-1,13)
        i,k,h,c=(y[c>0] for y in (i,k,h,c))
        choices=w['moves'][i//N,:,x[i,k,h],pots[i,k,c-1]]
        true=choices[np.arange(len(i)),i%N]
        np.logical_and.at(ok,i,choices==true[:,None])
        x[i,k,h]=true
    mask=ok.reshape(G,N,N)
    assert mask.diagonal(axis1=1,axis2=2).all()
    g,i,j=np.where(mask)
    eq(mask[g,i],mask[g,j])
    paths=a.reshape(G,N,9,20)
    eq(paths[g,i],paths[g,j])
    return mask.astype(np.uint64)@(1<<np.arange(N,dtype=np.uint64))

def solver(path,name):
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        lib=tmp+'/solve.so'
        sub.run(['g++','-std=c++17','-shared','-fPIC','-O3',str(P/path),'-o',lib],check=True)
        fn=getattr(ct.CDLL(lib),name)
        fn.argtypes=[ct.c_void_p]*4+[ct.c_int]+[ct.c_void_p]*2
        fn.restype=None
    return fn

def unpack(masks,ids,values):
    lookup=dict(zip(map(int,ids),map(int,values)))
    reset=lookup[(1<<N)-1]/N
    known=sum(lookup[1<<i] for i in range(N))/N
    keep=np.empty(masks.shape[:2])
    count=np.empty_like(keep)
    for i in np.ndindex(keep.shape):
        parts=list(map(int,np.unique(masks[i])))
        assert sum(p.bit_count() for p in parts)==N and np.bitwise_or.reduce(parts)==(1<<N)-1
        keep[i]=sum(lookup[p] for p in parts)/N
        count[i]=sum(p.bit_count()**2 for p in parts)/N
    assert (reset<=keep).all() and (keep<=known).all() and 0<=reset<=known<=45
    return dict(keep=keep,count=count,known=known,reset=reset)

def plan(job):
    sp,i,w,masks,solvers=job
    guard()
    f=cell(sp,i)
    ids=np.unique(np.r_[masks.ravel(),1<<np.arange(N,dtype=np.uint64),np.array([(1<<N)-1],np.uint64)])
    assert ids.dtype==np.uint64
    if not f.exists():
        args=[np.ascontiguousarray(y,np.int32) for y in
             [w['moves'][i],w['pay'][i],w['end_stones'][i,0,0],w['end_pots'][i,0,0]]]
        assert [y.shape for y in args]==[(48,8,6),(8,),(3,),(12,)]
        assert all(y.min()>=0 and y.max()<mx for y,mx in zip([args[0],*args[2:]],[8,8,6]))
        vals=[]
        for fn in solvers:
            v=np.empty(len(ids),np.int32)
            fn(*[y.ctypes.data for y in args],len(ids),ids.ctypes.data,v.ctypes.data)
            vals.append(v)
        eq(*vals)
        write(f,split=sp,index=i,bank=digest(D/(sp+'.npz')),protocol=digest(PLAN),
            masks=masks,ids=ids,values=v,**unpack(masks,ids,v))
    with np.load(f) as a:
        assert a['protocol']==digest(PLAN) and a['bank']==digest(D/(sp+'.npz')) and a['index']==i and a['split']==sp
        eq(a['masks'],masks);eq(a['ids'],ids)
        r=unpack(masks,ids,a['values'])
        for k,v in r.items():eq(v,a[k])
        return r
def publish(traces,plans):
    ix=np.random.default_rng(BS).integers(G,size=(10000,G))
    def stat(x):
        y=x.mean(0)
        lo,hi=np.percentile(y[ix].mean(1),[2.5,97.5])
        return dict(mean=y.mean(),lo=lo,hi=hi,seeds=x.mean(1).tolist())
    stats={};episodes=[];paired=[];summary=[];jobs=[]
    for sp in SPLITS:
        q=stats[sp]={};scores={};last={};gap={}
        reset=np.tile([plans[sp,i]['reset'] for i in range(G)],(3,1))
        known=np.tile([plans[sp,i]['known'] for i in range(G)],(3,1))
        q['Reset']=stat(reset);q['Known']=stat(known);q['Known-Reset']=stat(known-reset)
        info={}
        for j,m in enumerate(BASE):
            keep=np.stack([plans[sp,i]['keep'][:,j] for i in range(G)],axis=1)
            count=np.stack([plans[sp,i]['count'][:,j] for i in range(G)],axis=1)
            info[m]=keep-reset
            q[m+'/keep']=stat(keep);q[m+'/keep_gain']=stat(info[m]);q[m+'/support']=stat(count)
            for arm in arms(m):
                y=np.stack([traces[s,m,sp][arm] for s in SS])
                key=m+'/'+arm
                scores[key]=y.sum(2).reshape(3,G,-1).mean(-1)
                last[key]=y[:,:,9].reshape(3,G,-1).mean(-1)
                q[key+'/cumulative']=stat(scores[key])
                q[key+'/final']=stat(last[key])
                for seed,curve in zip((*SS,'mean'),[*y.mean(1),y.mean((0,1))]):
                    for h in range(10):
                        episodes.append(f'|{sp}|{key} [mixed · includes heuristic]|{seed}|{h+1}|{curve[h]:.5f}|—|—|{curve[:h+1].sum():.5f}|—|—|—|')
                summary.append(f"|{sp}|{key} [mixed · includes heuristic]|{last[key].mean():.4f}|{scores[key].mean():.4f}|—|—|")
            for arm in arms(m):
                if arm!='Same':
                    z=last[m+'/Same']-last[m+'/'+arm]
                    np.testing.assert_allclose(z,scores[m+'/Same']-scores[m+'/'+arm],rtol=0,atol=1e-10)
                    q[m+'/Same-'+arm]=stat(z)
                    if arm=='Wrong':gap[m]=z
        for m in BASE:
            if m!='FM':q['FM-'+m+'/gap']=stat(gap['FM']-gap[m])
            for ref in ('DPT','ASTEROID','Replay','FM'):
                if ref!=m:
                    q[m+'-'+ref+'/info']=stat(info[m]-info[ref])
                    for arm in ARMS:
                        q[m+'-'+ref+'/'+arm+'/cumulative']=stat(scores[m+'/'+arm]-scores[ref+'/'+arm])
        for k,v in q.items():
            paired.append(f"|{sp}|{k}|{v['mean']:.5f}|[{v['lo']:.5f}, {v['hi']:.5f}]|"+' / '.join(f'{x:.5f}' for x in v['seeds'])+'|—|—|')
    dec=decision(stats)
    write(D/'statistics.json',**stats)
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    desc='Cost, budget and violation rate are undefined. 95% intervals from 10,000 resamples of 64 groups after averaging fixed seeds. keep_gain is Keep−Reset, gap is Same−Wrong, final is episode 10, cumulative is the cumulative Return. For within-policy intervention differences, the last-episode and cumulative differences are equal.'
    (D/'episodes.md').write_text('\n'.join(['# E342 · All episodes','',rules,'',desc,'','|Split|Policy|Seed|Episode|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|',*episodes])+'\n')
    (D/'contrasts.md').write_text('\n'.join(['# E342 · Paired differences','',rules,'',desc,'','|Split|Metric|Mean|Interval|52 / 53 / 54|Cost|Violation rate|','|---|---|---|---|---|---|---|',*paired])+'\n')
    a=stats['OOD']['FM/Same-Wrong']
    lines=['# E342 · Collection and use under all 48 Alchemy rules','',dec,'',
        f"Primary contrast OOD FM Same−Wrong {a['mean']:+.5f} [{a['lo']:+.5f}, {a['hi']:+.5f}], practical threshold +0.50.",
        "Plan values are distinguished from actual rollout scores. Keep is the information collected by Same, Reset is all 48, Known is given the ground truth.",
        rules,desc,'[All episodes](E342/episodes.md) · [Paired differences](E342/contrasts.md)','',
        '|Split|Collection policy|Keep|Reset|Known|Keep−Reset [95%]|Candidates|','|---|---|---:|---:|---:|---|---:|',
        *[f"|{sp}|{m} [mixed · includes heuristic]|{q[m+'/keep']['mean']:.4f}|{q['Reset']['mean']:.4f}|{q['Known']['mean']:.4f}|{v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]|{q[m+'/support']['mean']:.3f}|" for sp,q in stats.items() for m in BASE for v in [q[m+'/keep_gain']]],'',
        '|Split|Policy/condition|Episode-10 Return|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|',*summary,
        '','|Split|Paired difference|Cumulative Return difference|95% interval|52 / 53 / 54|Cost|Violation rate|','|---|---|---|---|---|---|---|',
        *[v for v in paired if '/Same-' in v or '/gap|' in v]]
    for m in BASE:
        for arm in arms(m):
            for s in SS:
                curve=[dict(episode=i+1) for i in range(10)]
                for sp in SPLITS:
                    y=traces[s,m,sp][arm].mean(0)
                    for i,row in enumerate(curve):
                        row[sp+'/episode']=i+1
                        row[sp+'/return']=float(y[i])
                        row[sp+'/cumulative_return']=float(y[:i+1].sum())
                if arm=='Same':
                    for sp in SPLITS:
                        for k,src in [('keep',m+'/keep'),('reset','Reset'),('gap',m+'/keep_gain'),('support',m+'/support')]:
                            curve[-1][sp+'/'+k]=stats[sp][src]['seeds'][SS.index(s)]
                md,rr=package('E342','Alchemy recovery','Wrong',m+'_'+arm,s,curve,eval_seed=[ES,ES+1],K=10,H=20,
                    retained_history=arm!='Empty',trials_per_split=B,rules=rules,intervention=arm,policy=m)
                md['job_type']='eval'
                md['config'].update(comparison_suite='alchemy_recovery',comparison_variable='public_history_48',training_budget='E209 frozen')
                jobs.append((md,rr))
    assert len(jobs)==90
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E342',lines,dec,paths(),lambda:jobs)
    log(dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(d,s,m).exists() for d,s in keys for m in BASE):
            ssh('umask 077; mkdir -p '+R)
            upload(GPU);upload(CODE)
        with ThreadPoolExecutor(6) as pool:list(pool.map(worker,keys))
        guard(True)
        traces={};plans={}
        solvers=[solver('fullset_plan.cpp','adaptive'),solver('fullset_audit.cpp','audit')]
        for d,sp in enumerate(SPLITS):
            with np.load(D/(sp+'.npz')) as file:w=dict(file)
            masks=np.empty((G,len(SS),len(BASE),N),np.uint64)
            for j,s in enumerate(SS):
                for k,m in enumerate(BASE):
                    with np.load(dst(d,s,m)) as f:
                        traces[s,m,sp],masks[:,j,k]=inspect(f,w,s,m,sp)
                log(f'{sp} s{s} actions and public information verified')
            jobs=[(sp,i,w,masks[i],solvers) for i in range(G)]
            with ThreadPoolExecutor(6) as pool:
                for i,r in enumerate(pool.map(plan,jobs)):plans[sp,i]=r
            log(f'{sp} adaptive plans for 64 groups verified')
        guard(True)
        assert set((ROOT/'raw').glob('E342-*.npz'))==set(paths())
        publish(traces,plans)
    assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths()}
    try:sub.run([sys.executable,__file__,'sync'],timeout=360,check=True)
    except sub.SubprocessError:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E342','E342')
    log('publication complete')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not any(f.exists() for f in paths())
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        prepare()
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish as send
        send([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
