"""E359. Value of anticipatory information in a fixed inventory. CPU structural calculation."""
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from shape_publish import report,package
from alchemy_bound import codes
import numpy as np
import itertools,time,json,os,sys,fcntl,subprocess,traceback,tempfile,ctypes as ct
from pathlib import Path
D=out(359)
PLAN=REPO/'research/protocols/20261222_alchemy_ties.md'
AUDIT=P/'ties_audit.cpp'
G=128
METH=('Uniform','Gini','Best','Bayes')
KEYS=(*METH,'gap','gini_gain','tie_loss','rank_loss','first_tv','six')
SEEDS=(2040410000,2040420000)
BS=2040440000
JOBS=list(itertools.product(SPLITS,range(G)))
def dst(sp,i):return raw(359,i,'Ties',sp)
def log(msg):
    line=time.strftime('%F %T KST | E359 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),AUDIT,P/'lookahead_plan.cpp',P/'fullset_plan.cpp',P/'fullset_audit.cpp',P/'ties_plan.cpp',P/'alchemy_bound.py',
           P/'fixed_trial.py',P/'shape_publish.py',P/'official_bank.py',v/'symbolic_alchemy.py',
           v/'types/graphs.py',v/'types/stones_and_potions.py']
    return dict(experiment_id='E359',baseline='Uniform',comparison_suite='alchemy_ties',
        comparison_variable='tie_resolution',methods=METH,seeds=[359],eval_seed=SEEDS,
        permutation_seed=2040430000,bootstrap_seed=BS,K=10,H=20,groups=G,trials_per_split=G,
        retained_history=False,attempt=1,protocol=digest(PLAN),training_budget='CPU 0 updates',
        tags=['E359','alchemy-ties','icrl-comparison'],primary='OOD Six Bayes minus Uniform and excess over Other, OOD Gini minus Uniform',
        threshold=.5,expected=len(JOBS),trigger='256 dual checked independent draws',
        evaluation_protocol='offline common 48 mappings on tenth inventory only',template='paired intervals, cells, links',
        sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(359):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)
def solver(cpp,name):
    with tempfile.TemporaryDirectory() as tmp:
        lib=tmp+'/dp.so'
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(cpp),'-o',lib],check=True)
        fn=getattr(ct.CDLL(lib),name)
        fn.argtypes=[ct.c_void_p]*6
        fn.restype=None
    def solve(w):
        arr=[np.ascontiguousarray(w[k],np.int32) for k in ('moves','pay','stones','pots')]
        assert [x.shape for x in arr]==[(48,8,6),(8,),(3,),(12,)]
        for t,limit in [(arr[0],8),(arr[2],8),(arr[3],6)]:
            assert t.min()>=0 and t.max()<limit
        assert arr[1].max()==15
        val=np.full(4,np.nan)
        roots=np.zeros(51,np.uint64)
        fn(*[x.ctypes.data for x in arr],val.ctypes.data,roots.ctypes.data)
        return val,roots
    return solve

def calc(v,roots,pots):
    assert v.shape==(4,) and roots.shape==(51,)
    u,g,b,a=v/48
    assert 0<=min(g,u)<=max(g,u)<=b+1e-9 and b<=a<=45
    assert b*48==round(b*48) and a*48==round(a*48)
    full,subset=map(int,roots[:2])
    q=roots[2:]
    assert 0<subset and subset&full==subset and q[0]>0
    assert sum(1<<int(i) for i in np.flatnonzero(q==q.max()))==full
    tv=1-subset.bit_count()/full.bit_count()
    return np.array([u,g,b,a,a-u,g-u,b-u,a-b,tv,len(np.unique(pots))==6])

def generate():
    from official_bank import native,tables,al
    cs=al.possible_constraints()
    graph=al.graph_distr
    distribution=graph(cs)
    al.possible_constraints=lambda:cs
    al.graph_distr=lambda x:distribution if x is cs else graph(x)
    for sp,i in JOBS:
        guard()
        k=SPLITS.index(sp)
        seed=SEEDS[k]+i
        r=tables(native('rotation_and_'+('bottleneck3' if k else 'random_bottleneck'),seed))
        z,m=codes(r)
        ids=np.random.default_rng(2040430000+1000*k+i).permutation(48)
        assert len(np.unique(r['obs'][:8],axis=0))==8
        yield sp,i,dict(protocol=digest(PLAN),source=seed,index=i,split=sp,obs=r['obs'],pay=r['pay'],
                    stones=r['stones'][-1],pots=r['pots'][-1],moves=m[ids],world=z[ids],ids=ids)
def aggregate(rows):
    stats={}
    for k,sp in enumerate(SPLITS):
        x=np.stack([rows[sp,i] for i in range(G)])
        rng=np.random.default_rng(BS+k)
        t=stats[sp]={}
        def put(name,mean,draws):
            lo,hi=np.quantile(draws,[.025,.975])
            t[name]=dict(mean=float(mean),lo=float(lo),hi=float(hi))
        idx=rng.integers(G,size=(10000,G))
        for j,name in enumerate(KEYS):put(name,x[:,j].mean(),x[idx,j].mean(1))
        draw=[]
        for flag,key in [(1,'six_gap'),(0,'other_gap')]:
            vals=x[x[:,-1]==flag,4]
            if not len(vals):
                raise ValueError('classification verdict on hold because of an empty class')
            draw.append(rng.choice(vals,(10000,len(vals))).mean(1))
            put(key,vals.mean(),draw[-1])
        put('excess',t['six_gap']['mean']-t['other_gap']['mean'],draw[0]-draw[1])
    return stats
def decide(t):
    a,i=t['OOD'],t['ID']
    x,z=a['six_gap'],a['excess']
    if any(not 16<=v['six']['mean']*G<=G-16 for v in t.values()):call='insufficient samples, on hold'
    elif x['hi']<.5 or z['hi']<=0:call='practical size below threshold'
    elif x['mean']>=.5 and min(x['lo'],z['lo'],i['six_gap']['mean'])>0:call='supported'
    else:call='on hold'
    g=a['gini_gain']
    if g['hi']<.5:info='practical size below threshold'
    elif g['mean']>=.5 and min(g['lo'],i['gini_gain']['mean'])>0:info='supported'
    else:info='on hold'
    return 'six-color public classification '+call+' · candidate-count-reducing tie-breaking '+info
def publish(rows):
    t=aggregate(rows)
    write(D/'statistics.json',**t)
    dec=decide(t)
    rules=PLAN.read_text().split('## Conditions')[1].split('## Verdict')[0].strip()
    lines=['# E359 · Tie-breaking by potion color and information in Alchemy · offline diagnostic','',dec,'',
           'gap is Bayes−Uniform, gini_gain is Gini−Uniform, tie_loss is Best−Uniform, rank_loss is Bayes−Best, first_tv is the first-action TV, six is the fraction of six-color inventories. six_gap and other_gap are the per-class gap, excess is their difference. 10,000 resamples of 128 groups per split. [All inventories](E359/cells.md)','',
           rules,'','|Split|Metric|Mean|95% interval|','|---|---|---:|---|']
    for sp in SPLITS:
        for k,v in t[sp].items():
            lines.append(f"|{sp}|{k}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|")
    long=['# E359 · Per-group values','',rules,'','|Split|Group|Generation seed|'+'|'.join(KEYS)+'|','|---|---|---|'+'---:|'*len(KEYS)]
    for sp,i in JOBS:
        with np.load(dst(sp,i)) as f:seed=int(f['source'])
        long.append(f'|{sp}|{i}|{seed}|'+''.join(f'{x:.6f}|' for x in rows[sp,i]))
    (D/'cells.md').write_text('\n'.join(long)+'\n')
    jobs=[]
    for m in METH:
        row={}
        for sp in SPLITS:
            row[sp+'/value']=t[sp][m]['mean']
            if m=='Bayes':row.update({sp+'/'+k:v['mean'] for k,v in t[sp].items() if k not in METH})
        md,vals=package('E359','Alchemy ties','Uniform',m,359,[row],eval_seed=list(SEEDS),K=10,H=20,
            history='tenth inventory only, retain public feedback within inventory',trials_per_split=G,rules=rules,bootstrap_seed=BS,attempts=1)
        md['config'].update(comparison_suite='alchemy_ties',comparison_variable='tie_resolution')
        jobs.append((md,vals))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E359',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
    log(dec)
def solve_one(item):
    guard()
    sp,i,w=item
    target=dst(sp,i)
    fresh=not target.exists()
    def check(v,roots):
        other,mask=audit(w)
        np.testing.assert_array_equal(roots,mask)
        np.testing.assert_array_equal(v[2:],other[2:])
        np.testing.assert_allclose(v,other,atol=1e-9,rtol=0)
    if fresh:
        v,roots=primary(w)
        check(v,roots)
        write(target,**w,values=v,roots=roots,metrics=calc(v,roots,w['pots']))
    with np.load(target) as f:
        for k,a in w.items():np.testing.assert_array_equal(f[k],a)
        if not fresh:check(f['values'],f['roots'])
        val=calc(f['values'],f['roots'],w['pots'])
        np.testing.assert_array_equal(val,f['metrics'])
    return (sp,i),val
def pipeline():
    from concurrent.futures import ThreadPoolExecutor,as_completed
    global primary,audit
    guard(True)
    primary=solver(P/'ties_plan.cpp','ties_plan')
    audit=solver(AUDIT,'ties_audit')
    rows={}
    with ThreadPoolExecutor(6) as pool:
        pending=[pool.submit(solve_one,item) for item in generate()]
        for job in as_completed(pending):
            cell,val=job.result()
            rows[cell]=val
            if len(rows)%8==0:log(f'{len(rows)}/{len(JOBS)} checked')
    assert set(rows)==set(JOBS)
    guard(True)
    assert set((ROOT/'raw').glob('E359-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E359','E359')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E359-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish as send
        send([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
