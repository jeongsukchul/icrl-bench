"""E344. Independent diagnostic of code readout and policy sensitivity."""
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
D=out(344)
GPU=P/'signal_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_alchemy_344'
PLAN=REPO/'research/protocols/20261222_alchemy_signal.md'
SEEDS=(2038910000,2038920000)
ES,BS=2038940000,2038950000
keys=list(itertools.product((1,0),SS))

eq=np.testing.assert_array_equal
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E344-{SPLITS[d]}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def cell(d):return raw(344,0,'Q',SPLITS[d])
def paths():return [dst(d,s,m) for d,s in keys for m in BASE]+[cell(d) for d in range(2)]
def model(s,m):return modeldir(209,s)/(m+'.msgpack')
def log(msg):
    line=time.strftime('%F %T KST | E344 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f: print(line,file=f)
    print(line,flush=True)
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    fs=[Path(__file__),PLAN,GPU,CODE,training(209),P/'shape_publish.py',P/'public_options.py',P/'alchemy_bound.py',
        P/'alchemy_recovery.py',P/'choice_values.cpp',P/'official_teacher.cpp',P/'recovery_gpu.py',ROOT/'deps/teacher177.so',P/'official_bank.py',P/'official_env.py',P/'parity_run.py',
        P/'alchemy_twins.py',P/'fixed_trial.py',v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    for d,s in keys:
        fs.extend([inp(d,s),D/(SPLITS[d]+'.npz')])
        for m in BASE:
            f=model(s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(training(209))
            fs.extend([f,f.with_suffix('.json')])
    return dict(experiment_id='E344',baseline='DPT',comparison_suite='alchemy_signal',
        comparison_variable='code_and_policy',methods=BASE,arms=['sample','center','truth','paired swap'],seeds=SS,
        eval_seed=[ES,ES+1],world_starts=SEEDS,permutation_seed=2038930000,bootstrap_seed=BS,
        K=10,H=20,groups=G,trials_per_split=B,retained_history=True,attempt=1,protocol=digest(PLAN),
        training_budget='E209 frozen 0 updates',tags=['E344','alchemy-signal','icrl-comparison'],
        primary='OOD FM S and T after P lower >= 0.50',
        threshold=.05,expected=len(paths()),trigger='42 code/probability tables and two Q tables',
        evaluation_protocol='48 mappings, two donors, 16 draws, trial 10 first query after 180 transitions',
        template='paired intervals, donor means, local runs and diagnostic controls',files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(344):raise SystemExit(8)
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
            order=np.random.default_rng(2038930000+1000*d+i).permutation(N)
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
    with (ROOT/'logs'/f'E344-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in ([True,False] if d==1 else [False,True]):
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu signal_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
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
    log(f'{SPLITS[d]} s{s} 7 methods complete')
def build():
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        lib=tmp+'/values.so'
        sub.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(P/'choice_values.cpp'),'-o',lib],check=True)
        fn=ct.CDLL(lib).values
        fn.argtypes=[ct.c_int]+[ct.c_void_p]*5
        fn.restype=None
        return fn

def table(d,w,fn):
    from official_env import labels
    guard()
    path=cell(d)
    moves=w['moves'].reshape(B,8,6);pay=w['pay'].repeat(N,0)
    pots=w['end_pots'].reshape(G,1,12).repeat(N,0)
    st=np.zeros((B,20,15),np.int32);st[:,:,:3]=8
    st[:,0,:3]=w['end_stones'].reshape(G,3).repeat(N,0);st[:,0,3:]=1
    if not path.exists():
        arr=[np.ascontiguousarray(v,np.int32) for v in (moves,pay,pots,st)]
        assert np.isin(moves,np.arange(8)).all() and np.isin(pots,np.arange(6)).all()
        q=np.full((B,20,40),-100,np.int32)
        for j in range(0,B,96):
            guard()
            fn(96,*[v[j:j+96].ctypes.data for v in [*arr,q]])
        write(path,q=q[:,0],bank=digest(D/(SPLITS[d]+'.npz')),protocol=digest(PLAN))
    with np.load(path) as f:
        assert f['bank']==digest(D/(SPLITS[d]+'.npz')) and f['protocol']==digest(PLAN)
        q=f['q']
    assert q.shape==(B,40) and q.min()>=-3 and q.max()<=45
    eq(q.max(1),labels(dict(moves=moves,pay=pay,pots=pots),st[:,:1,None])[1][:,0,0])
    q=q.reshape(G,N,40)
    return q*N-q.sum(1,keepdims=True)

def score(t,D):
    # D is integer 48 times the within-inventory advantage. Keep exact action ties.
    best=t==t.max(-1,keepdims=True)
    return (best*D).sum(-1)/best.sum(-1)/N

def shared(w,z,D):
    from alchemy_recovery import replay,partition
    a=z['action'].reshape(2,B,9,20)
    r=z['reward'].reshape(a.shape)
    pre={k:v[sources('Same')[0]] for k,v in flat(w,False).items()}
    ans=[]
    for act,rew in zip(a,r):
        replay(pre,act,rew)
        mask=partition(w,act)
        use=((mask[:,:,None]>>np.arange(N,dtype=np.uint64))&1).astype(int)
        assert use.diagonal(axis1=1,axis2=2).all()
        ans.append(score(use@D,D))
    return dict(P=np.asarray(ans),K=np.broadcast_to(D.max(2)/N,(2,G,N)))

def decode(bank,delta,z):
    # z: [donor, group, rule, sample, field].
    def one(u):
        u=u.astype(float)
        sq=(bank*bank).sum(-1)[:,None,:]-2*u.reshape(G,-1,69)@bank.transpose(0,2,1)
        ix=sq.argmin(-1).reshape(G,N,-1)
        g=np.arange(G)[:,None,None]
        val=score(delta[g,ix],delta[:,:,None])
        return val.mean(-1),(ix==np.arange(N)[None,:,None]).mean(-1)
    vals,acc=zip(*(one(u) for u in z))
    return np.stack(vals),np.stack(acc)

def diagnostic(w,z,D,base,m):
    def prob(k,n=None):
        p=z[k].astype(float)
        assert p.shape==((2,B,n,40) if n else (2,B,40))
        assert np.isfinite(p).all() and p.min()>=0
        np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
        return p.mean(2) if n else p
    def value(p):return (p.reshape(2,G,N,40)*D).sum(-1)/N
    latent=m in BASE[3:]
    p=prob('pi',16 if latent else 1)
    vals=dict(base,U=value(p))
    if latent:
        x=z['z'];y=z['center']
        assert x.shape==(2,B,16,69) and np.isfinite(x).all() and np.isfinite(y).all()
        np.testing.assert_allclose(x.astype(float).mean(2),y,atol=2.e-6,rtol=2.e-6)
        if m=='Point':
            # Mean of identical vectors is exactly the first vector. Avoid rounding
            # 16 repeated additions and a separate accelerator matmul for that identity.
            for field in ('z','pi','swap'):
                a=z[field]
                eq(a,np.broadcast_to(a[:,:,:1],a.shape))
            prob('mean');prob('other')
            y=x[:,:,0]
            z=dict(z,mean=z['pi'][:,:,0],other=z['swap'][:,:,0])
        bank=w['world'].astype(float)
        vals['S'],vals['hit']=decode(bank,D,x.reshape(2,G,N,16,69))
        vals['M'],vals['hit_mean']=decode(bank,D,y.reshape(2,G,N,1,69))
        vals['Z']=value(p-prob('swap',16))
        vals['C']=value(prob('mean')-prob('other'))
        vals['T']=value(prob('known')-prob('wrong'))
        assert (vals['K']+1e-5>=np.maximum(vals['S'],vals['M'])).all()
        if m=='Point':
            eq(x,np.broadcast_to(x[:,:,:1],x.shape))
            eq(vals['Z'],vals['C']);eq(vals['S'],vals['M'])
    return vals

def audit(k,w,D):
    guard(True)
    d,s=k
    result={}
    for m in BASE:
        with np.load(dst(d,s,m)) as f:z=dict(f)
        assert z['signature']==digest(inp(d,s)) and z['method']==m and z['seed']==s and z['split']==SPLITS[d]
        assert z['eval_seed']==ES+d and z['protocol']==digest(PLAN) and z['bank']==digest(out(344)/(SPLITS[d]+'.npz'))
        assert str(z['target']) in ('a6000','v100') and int(z['device']) in ((3,1,2) if z['target']=='a6000' else (0,2,4,7,1,5,6))
        eq(w['world'],z['world'])
        if m=='DPT':
            ref=z;base=shared(w,z,D)
        else:
            for name in ('action','reward','uuid'):eq(z[name],ref[name])
        result[m]=diagnostic(w,z,D,base,m)
    log(f'{SPLITS[d]} s{s} observations, samples, probabilities and values verified')
    return result

def decision(st):
    if st['OOD']['FM/P']['lo']<.5:return 'on hold · too few opportunities from public cues'
    def rule(k):
        r=st['OOD']['FM/'+k]
        if r['hi']<.05:return 'below threshold'
        if r['mean']>=.05 and min(*r['seeds'],r['lo'],st['ID']['FM/'+k]['mean'])>0:return 'supported'
        return 'on hold'
    return 'FM sample readout S '+rule('S')+' · ground-truth-code policy use T '+rule('T')
def publish(raws):
    ix=np.random.default_rng(BS).integers(G,size=(10000,G))
    def stat(x):
        y=x.mean((0,1,3))
        lo,hi=np.percentile(y[ix].mean(1),[2.5,97.5])
        return dict(mean=float(y.mean()),lo=float(lo),hi=float(hi),seeds=x.mean((1,2,3)).tolist(),
            DPT=float(x[:,0].mean()),ASTEROID=float(x[:,1].mean()))
    st={};brief=[];pairs=[];jobs=[]
    for d,sp in enumerate(SPLITS):
        q=st[sp]={}
        vals={m:{k:np.stack([raws[d,s][m][k] for s in SS]) for k in raws[d,SS[0]][m]} for m in BASE}
        for m in BASE:
            for k,x in vals[m].items():
                q[m+'/'+k]=stat(x)
                if k not in ('U','S','M','T','Z','C'):continue
                for ref in ('DPT','ASTEROID','FM'):
                    if ref!=m and k in vals[ref]:q[m+'-'+ref+'/'+k]=stat(x-vals[ref][k])
            def fmt(k):
                a=q.get(m+'/'+k)
                return f"{a['mean']:+.6f} [{a['lo']:+.6f}, {a['hi']:+.6f}]" if a else 'not applicable'
            brief.append('|'+sp+'|'+m+' [mixed · includes heuristic]|'+'|'.join(map(fmt,['P','K','U','S','M','T','Z','C','hit','hit_mean']))+'|')
        for name,v in q.items():
            pairs.append(f"|{sp}|{name}|{v['mean']:.7f}|[{v['lo']:.7f}, {v['hi']:.7f}]|"+' / '.join(f'{x:.7f}' for x in v['seeds'])+f"|{v['DPT']:.7f}|{v['ASTEROID']:.7f}|")
    dec=decision(st)
    write(D/'statistics.json',**st)
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    text='Offline first-query diagnostic. P public-history readout, K optimal relative value, U relative value of the normal action, S sample readout, M mean readout, and policy use of T the actual code, Z the sample, C the mean code. hit and hit_mean are 0~1. Estimation metrics are not applicable to direct policies. 95% intervals from resampling 64 groups.'
    (D/'contrasts.md').write_text('\n'.join(['# E344 · Paired statistics and per-collector means',dec,rules,text,'','|Split|Contrast|Mean|Interval|52 / 53 / 54|DPT collection|ASTEROID collection|','|---|---|---|---|---|---|---|',*pairs])+'\n')
    lines=['# E344 · Sample readout and action use in Alchemy','',dec,'',rules,'',text,
        'Verification correction · for Point, the 16 identical vectors and action probabilities were averaged exactly as the first value. The difference from the original separately computed result is preserved in the [verification record](../../../../research/evidence/20261222_program/point_344.txt).',
        'OOD P lower bound 0.50, FM S and T thresholds 0.05 each. [Seeds and paired differences](E344/contrasts.md) · [Statistics](E344/statistics.json)','',
        '|Split|Method|P|K|U|S|M|T|Z|C|hit|hit_mean|','|'+'---|'*12,*brief]
    for m in BASE:
        for i,s in enumerate(SS):
            row={sp+'/'+k:v['seeds'][i] for sp in SPLITS for name,v in st[sp].items() for method,k in [name.split('/')] if method==m}
            row['diagnostic_step']=1
            md,rr=package('E344','Alchemy signal','DPT',m,s,[row],eval_seed=[ES,ES+1],K=10,H=20,
                retained_history=True,trials_per_split=B,rules=rules,intervention='code readout',policy=m)
            md['config'].update(comparison_suite='alchemy_signal',comparison_variable='code_and_policy',training_budget='E209 frozen')
            jobs.append((md,rr))
    assert len(jobs)==21
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E344',lines,dec,paths(),lambda:jobs)
    log(dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(d,s,m).exists() for d,s in keys for m in BASE):
            ssh('umask 077; mkdir -p '+R)
            for f in [GPU,CODE,P/'recovery_gpu.py']:upload(f)
        banks=[]
        for sp in SPLITS:
            with np.load(D/(sp+'.npz')) as z:banks.append(dict(z))
        fn=build()
        def run(k):
            worker(k)
            return audit(k,banks[k[0]],tables[k[0]].result())
        with ThreadPoolExecutor(2) as cpu, ThreadPoolExecutor(6) as pool:
            tables=[cpu.submit(table,d,w,fn) for d,w in enumerate(banks)]
            results=dict(zip(keys,pool.map(run,keys)))
        guard(True)
        assert set((ROOT/'raw').glob('E344-*.npz'))==set(paths())
        publish(results)
    assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths()}
    try:sub.run([sys.executable,__file__,'sync'],timeout=360,check=True)
    except sub.SubprocessError:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E344','E344')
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
