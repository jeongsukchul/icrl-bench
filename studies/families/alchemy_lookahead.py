"""E358. Value of anticipatory information in a fixed inventory. CPU structural calculation."""
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from shape_publish import report,package
from alchemy_bound import codes
import numpy as np
import itertools,time,json,os,sys,fcntl,subprocess,traceback,tempfile,ctypes as ct
from pathlib import Path
D=out(358)
PLAN=REPO/'research/protocols/20261222_alchemy_lookahead.md'
AUDIT=P/'lookahead_audit.cpp'
G=64
METH=('QMDP','FirstOnly','Bayes','Known')
KEYS=(*METH,'gap','first_gap','later_gap','disjoint','any_gap','perfect_gap')
SEEDS=(2040310000,2040320000)
BS=2040340000
JOBS=list(itertools.product(SPLITS,range(G)))
def dst(sp,i):return raw(358,i,'Lookahead',sp)
def log(msg):
    line=time.strftime('%F %T KST | E358 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),AUDIT,P/'fullset_plan.cpp',P/'fullset_audit.cpp',P/'lookahead_plan.cpp',P/'alchemy_bound.py',
           P/'fixed_trial.py',P/'shape_publish.py',P/'official_bank.py',v/'symbolic_alchemy.py',
           v/'types/graphs.py',v/'types/stones_and_potions.py']
    return dict(experiment_id='E358',baseline='QMDP',comparison_suite='alchemy_lookahead',
        comparison_variable='anticipatory_rank',methods=METH,seeds=[358],eval_seed=SEEDS,
        permutation_seed=2040330000,bootstrap_seed=BS,K=10,H=20,groups=G,trials_per_split=G,
        retained_history=False,attempt=1,protocol=digest(PLAN),training_budget='CPU 0 updates',
        tags=['E358','alchemy-lookahead','icrl-comparison'],primary='OOD Bayes minus QMDP with optimal ties',
        threshold=.5,expected=len(JOBS),trigger='128 dual checked independent draws',
        evaluation_protocol='offline common 48 mappings on tenth inventory only',template='paired intervals, cells, links',
        sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(358):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)
def solver(cpp,name):
    with tempfile.TemporaryDirectory() as tmp:
        lib=tmp+'/dp.so'
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(cpp),'-o',lib],check=True)
        fn=getattr(ct.CDLL(lib),name)
        fn.argtypes=[ct.c_void_p]*5
        fn.restype=None
    def solve(w):
        arr=[np.ascontiguousarray(w[k],np.int32) for k in ('moves','pay','stones','pots')]
        assert [x.shape for x in arr]==[(48,8,6),(8,),(3,),(12,)]
        for t,limit in [(arr[0],8),(arr[2],8),(arr[3],6)]:
            assert t.min()>=0 and t.max()<limit
        assert arr[1].max()==15
        val=np.full(102,-1,np.int32)
        fn(*[x.ctypes.data for x in arr],val.ctypes.data)
        return val
    return solve

def calc(v):
    assert v.shape==(102,) and v.dtype==np.int32
    assert 0<=v[0]<=v[1]<=v[2]<=v[3]<=48*45
    q,a=v[4::2],v[5::2]
    assert q[0]==a[0]>=0 and (q>=a).all() and (a>=-1).all()
    np.testing.assert_array_equal(q==-1,a==-1)
    assert q.max()<=v[3] and a.max()==v[2] and a[q==q.max()].max()==v[1]
    z,f,b,k=v[:4]/48.
    return np.array([z,f,b,k,b-z,b-f,f-z,float(b>f),float(b>z),k-b])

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
        ids=np.random.default_rng(2040330000+1000*k+i).permutation(48)
        assert len(np.unique(r['obs'][:8],axis=0))==8
        yield sp,i,dict(protocol=digest(PLAN),source=seed,index=i,split=sp,obs=r['obs'],pay=r['pay'],
                    stones=r['stones'][-1],pots=r['pots'][-1],moves=m[ids],world=z[ids],ids=ids)
def aggregate(rows):
    stats={}
    for k,sp in enumerate(SPLITS):
        x=np.stack([rows[sp,i] for i in range(G)])
        ix=np.random.default_rng(BS+k).integers(G,size=(10000,G))
        lo,hi=np.quantile(x[ix].mean(1),[.025,.975],axis=0)
        stats[sp]={key:dict(mean=m,lo=l,hi=h) for key,m,l,h in zip(KEYS,x.mean(0),lo,hi)}
    return stats
def decide(t):
    def rule(key):
        a=t['OOD'][key]
        if a['hi']<.5:return 'practical size below threshold'
        if a['mean']>=.5 and a['lo']>0 and t['ID'][key]['mean']>0:return 'supported'
        return 'on hold'
    call=rule('gap')
    first=rule('first_gap') if call=='supported' else 'test not entered'
    return 'additional value of planning that accounts for future observations '+call+' · effect of the first-choice constraint '+first
def publish(rows):
    t=aggregate(rows)
    write(D/'statistics.json',**t)
    dec=decide(t)
    rules=PLAN.read_text().split('## Conditions')[1].split('## Verdict')[0].strip()
    lines=['# E358 · Future observations and action ranking in Alchemy · offline diagnostic','',dec,'',
           'gap is Bayes−QMDP, first_gap is Bayes−FirstOnly, later_gap is FirstOnly−QMDP, perfect_gap is Known−Bayes. disjoint is the fraction with no jointly best first decision, any_gap is the fraction with positive gap. 10,000 paired resamples of 64 groups. [All inventories](E358/cells.md)','',
           rules,'','|Split|Metric|Mean|95% interval|','|---|---|---:|---|']
    for sp in SPLITS:
        for k,v in t[sp].items():
            lines.append(f"|{sp}|{k}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|")
    long=['# E358 · Per-group values','',rules,'','|Split|Group|Generation seed|'+'|'.join(KEYS)+'|','|---|---|---|'+'---:|'*len(KEYS)]
    for sp,i in JOBS:
        with np.load(dst(sp,i)) as f:seed=int(f['source'])
        long.append(f'|{sp}|{i}|{seed}|'+''.join(f'{x:.6f}|' for x in rows[sp,i]))
    (D/'cells.md').write_text('\n'.join(long)+'\n')
    jobs=[]
    for m in METH:
        row={}
        for sp in SPLITS:
            row[sp+'/value']=t[sp][m]['mean']
            if m=='Bayes':row.update({sp+'/'+k:t[sp][k]['mean'] for k in KEYS[4:]})
        md,vals=package('E358','Alchemy lookahead','QMDP',m,358,[row],eval_seed=list(SEEDS),K=10,H=20,
            history='tenth inventory only, retain public feedback within inventory',trials_per_split=G,rules=rules,bootstrap_seed=BS,attempts=1)
        md['config'].update(comparison_suite='alchemy_lookahead',comparison_variable='anticipatory_rank')
        jobs.append((md,vals))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E358',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
    log(dec)
def solve_one(item):
    guard()
    sp,i,w=item
    target=dst(sp,i)
    fresh=not target.exists()
    if fresh:
        v=primary(w)
        np.testing.assert_array_equal(v,audit(w))
        write(target,**w,values=v,metrics=calc(v))
    with np.load(target) as f:
        for k,a in w.items():np.testing.assert_array_equal(f[k],a)
        if not fresh:
            np.testing.assert_array_equal(f['values'],audit(w))
        val=calc(f['values'])
        np.testing.assert_array_equal(val,f['metrics'])
    return (sp,i),val
def pipeline():
    from concurrent.futures import ThreadPoolExecutor,as_completed
    global primary,audit
    guard(True)
    primary=solver(P/'lookahead_plan.cpp','solve_rank')
    audit=solver(AUDIT,'check_rank')
    rows={}
    with ThreadPoolExecutor(6) as pool:
        pending=[pool.submit(solve_one,item) for item in generate()]
        for job in as_completed(pending):
            cell,val=job.result()
            rows[cell]=val
            if len(rows)%8==0:log(f'{len(rows)}/{len(JOBS)} checked')
    assert set(rows)==set(JOBS)
    guard(True)
    assert set((ROOT/'raw').glob('E358-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E358','E358')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E358-*.npz'))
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
