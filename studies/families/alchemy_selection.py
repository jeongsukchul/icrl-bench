"""E345. Matched draw noise and public reaction ranking."""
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
D=out(345)
GPU=P/'selection_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_alchemy_345'
PLAN=REPO/'research/protocols/20261222_alchemy_selection.md'
SEEDS=(2039010000,2039020000)
ES,BS=2039040000,2039050000
keys=list(itertools.product((1,0),SS))

eq=np.testing.assert_array_equal
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E345-{SPLITS[d]}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def cell(d):return raw(345,0,'Q',SPLITS[d])
def paths():return [dst(d,s,m) for d,s in keys for m in BASE]+[cell(d) for d in range(2)]
def model(s,m):return modeldir(209,s)/(m+'.msgpack')
def log(msg):
    line=time.strftime('%F %T KST | E345 ')+msg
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
    return dict(experiment_id='E345',baseline='DPT',comparison_suite='alchemy_selection',
        comparison_variable='paired_public_selection',methods=BASE,arms=['U','A','W','Z','O'],seeds=SS,
        eval_seed=[ES,ES+1],world_starts=SEEDS,permutation_seed=2039030000,bootstrap_seed=BS,
        K=10,H=20,groups=G,trials_per_split=B,retained_history=True,attempt=1,protocol=digest(PLAN),
        training_budget='E209 frozen 0 updates',tags=['E345','alchemy-selection','icrl-comparison'],
        primary='OOD FM A-U and A-W then A-Z',
        threshold=.05,expected=len(paths()),trigger='42 paired noise tables and two Q tables',
        evaluation_protocol='48 mappings, two donors, 16 draws, trial 10 first query after 180 transitions',
        template='paired intervals, donor means, local runs and diagnostic controls',files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(345):raise SystemExit(8)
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
            order=np.random.default_rng(2039030000+1000*d+i).permutation(N)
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
    with (ROOT/'logs'/f'E345-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in ([True,False] if d==1 else [False,True]):
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu selection_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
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
    return q.astype(float)

def response(tokens,query):
    # No task labels, hidden nodes, transition graph or Q input.
    b=len(query)
    h=tokens.reshape(b,9,20,83)
    prev=h[:,:,:-1].reshape(b,-1,83)
    nxt=h[:,:,1:].reshape(b,-1,83)
    act=prev[:,:,41:81].argmax(-1)
    row,t=np.where((act>0)&((act-1)%13>0))
    stone,slot=np.divmod(act[row,t]-1,13)
    c=prev[row,t,15+2*(slot-1)]
    before=prev[row,t,:15].reshape(-1,3,5)[np.arange(len(row)),stone,:4]
    after=nxt[row,t,3+stone*5]
    change=after-before[:,3]
    total=np.zeros((b,3,12),float)
    counts=np.zeros_like(total)
    for i in range(3):
        same=np.all(before==query[row,i*5:i*5+4],axis=1)
        j,k=np.where(same[:,None] & (np.rint(query[row,15:39:2]*3)==np.rint(c[:,None]*3)))
        np.add.at(total[:,i],(row[j],k),change[j])
        np.add.at(counts[:,i],(row[j],k),1)
    score=np.zeros((b,40))
    score[:,1:].reshape(b,3,13)[:,:,1:]=total/np.maximum(counts,1)
    return score

def public_scores(w,z):
    from alchemy_recovery import replay
    pre={k:v[sources('Same')[0]] for k,v in flat(w,False).items()}
    q=z['query']
    eq(q[::2],q[1::2])
    assert q.shape==(B,41) and z['tokens'].shape==(2,B,180,83)
    end=flat(w,True)
    idx=np.arange(B)[:,None]
    eq(q[:,:15].reshape(B,3,5),end['obs'][idx,end['stones'][:,0]])
    eq(np.rint((q[:,15:39:2]+1)*3),end['pots'][:,0])
    scores=[]
    for tok,a,r in zip(z['tokens'],z['action'],z['reward']):
        replay(pre,a.reshape(B,9,20),r.reshape(B,9,20))
        eq(tok[:,:,41:81].argmax(-1),a)
        np.testing.assert_allclose(tok[:,:,-1],r/15,atol=1e-6)
        scores.append(response(tok,q))
    return np.stack(scores)

def choose(p,score):
    rank=(p*score[:,:,None]).sum(-1)
    good=rank==rank.max(-1,keepdims=True)
    return (p*good[...,None]).sum(-2)/good.sum(-1,keepdims=True)

def diagnostic(z,D,base,m):
    def prob(k):
        x=z[k].astype(float)
        assert x.shape==(2,B,16 if m in BASE[3:] else 1,40)
        assert np.isfinite(x).all() and x.min()>=0
        np.testing.assert_allclose(x.sum(-1),1,atol=1e-6)
        return x
    p=prob('pi')
    other=prob('swap') if m in BASE[3:] else p
    if m in BASE[3:]:
        assert z['z'].shape==(2,B,16,69) and np.isfinite(z['z']).all()
    if m=='Point':
        eq(p,np.broadcast_to(p[:,:,:1,:],p.shape))
    q=D.reshape(B,40)
    def val(pi):return (pi*q).sum(-1).reshape(2,G,N)
    u=val(p.mean(2))
    a=val(choose(p,base))
    v=val(choose(p,base[:,np.arange(B)^1]))
    zval=val(choose(other,base))
    o=(p*q[:,None]).sum(-1).max(-1).reshape(2,G,N)
    assert (o+1e-8>=np.maximum.reduce([a,u,v])).all()
    if m in BASE[:4]:
        for x in (a,v,o):np.testing.assert_allclose(x,u,atol=1e-8,rtol=0)
    return {'U':u,'A':a,'W':v,'Z':zval,'O':o,'A-U':a-u,'A-W':a-v,'A-Z':a-zval,'O-U':o-u}

def decision(st):
    def rule(k):
        r=st['OOD']['FM/'+k]
        if r['hi']<.05:return 'below threshold'
        if r['mean']>=.05 and min(*r['seeds'],r['lo'],st['ID']['FM/'+k]['mean'])>0:return 'supported'
        return 'on hold'
    if rule('O-U')=='below threshold':return 'below threshold · insufficient value upper bound of FM candidates'
    checks=[rule(k) for k in ('A-U','A-W')]
    if 'below threshold' in checks:return 'below threshold · FM public-reaction selection threshold not met · estimated-history test not entered'
    if 'on hold' in checks:return 'on hold · FM public-reaction selection uncertain · estimated-history test not entered'
    return 'FM public-reaction selection supported · additional contribution of estimated history '+rule('A-Z')

def audit(k,w,D):
    guard(True)
    d,s=k
    result={}
    for m in BASE:
        with np.load(dst(d,s,m)) as f:z=dict(f)
        assert z['signature']==digest(inp(d,s)) and z['method']==m and z['seed']==s and z['split']==SPLITS[d]
        assert z['eval_seed']==ES+d and z['protocol']==digest(PLAN) and z['bank']==digest(out(345)/(SPLITS[d]+'.npz'))
        assert str(z['target']) in ('a6000','v100') and int(z['device']) in ((3,1,2) if z['target']=='a6000' else (0,2,4,7,1,5,6))
        eq(w['world'],z['world'])
        if m=='DPT':
            ref=z;base=public_scores(w,z)
        else:
            for name in ('action','reward','uuid'):eq(z[name],ref[name])
        result[m]=diagnostic(z,D,base,m)
    log(f'{SPLITS[d]} s{s} observations, samples, probabilities and values verified')
    return result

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
                if k not in ('U','A'):continue
                for ref in ('DPT','ASTEROID','FM','Gaussian','GMM4'):
                    if ref!=m and k in vals[ref]:q[m+'-'+ref+'/'+k]=stat(x-vals[ref][k])
            def fmt(k):
                a=q.get(m+'/'+k)
                return f"{a['mean']:+.6f} [{a['lo']:+.6f}, {a['hi']:+.6f}]" if a else 'not applicable'
            brief.append('|'+sp+'|'+m+' [mixed · includes heuristic]|'+'|'.join(map(fmt,['U','A','W','Z','O','A-U','A-W','A-Z','O-U']))+'|')
        for name,v in q.items():
            pairs.append(f"|{sp}|{name}|{v['mean']:.7f}|[{v['lo']:.7f}, {v['hi']:.7f}]|"+' / '.join(f'{x:.7f}' for x in v['seeds'])+f"|{v['DPT']:.7f}|{v['ASTEROID']:.7f}|")
    dec=decision(st)
    write(D/'statistics.json',**st)
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    text='Offline diagnostic. Sample-uniform U, own reaction A, pair reaction W, pair estimate Z, [ground-truth reference] best O. Actual Q expectations and paired 95% intervals per group.'
    (D/'contrasts.md').write_text('\n'.join(['# E345 · Paired statistics and per-collector means',dec,rules,text,'','|Split|Contrast|Mean|Interval|52 / 53 / 54|DPT collection|ASTEROID collection|','|---|---|---|---|---|---|---|',*pairs])+'\n')
    lines=['# E345 · Public potion reactions and sample selection in Alchemy','',dec,'',rules,'',text,
        'OOD FM A−U and A−W thresholds 0.05 each. [Seeds and paired differences](E345/contrasts.md) · [Statistics](E345/statistics.json)','',
        '|Split|Method|U|A|W|Z|O|A−U|A−W|A−Z|O−U|','|'+'---|'*11,*brief]
    for m in BASE:
        for i,s in enumerate(SS):
            row={sp+'/'+k:v['seeds'][i] for sp in SPLITS for name,v in st[sp].items() for method,k in [name.split('/')] if method==m}
            row['diagnostic_step']=1
            md,rr=package('E345','Alchemy selection','DPT',m,s,[row],eval_seed=[ES,ES+1],K=10,H=20,
                retained_history=True,trials_per_split=B,rules=rules,intervention='public selection',policy=m)
            md['config'].update(comparison_suite='alchemy_selection',comparison_variable='paired_public_selection',training_budget='E209 frozen')
            jobs.append((md,rr))
    assert len(jobs)==21
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E345',lines,dec,paths(),lambda:jobs)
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
        assert set((ROOT/'raw').glob('E345-*.npz'))==set(paths())
        publish(results)
    assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths()}
    try:sub.run([sys.executable,__file__,'sync'],timeout=360,check=True)
    except sub.SubprocessError:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E345','E345')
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
