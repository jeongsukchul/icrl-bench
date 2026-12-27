"""E300. Nested information sets at fixed inventory. CPU structural calculation."""
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from shape_publish import report,package
from alchemy_bound import codes
import numpy as np
import itertools,time,json,os,sys,fcntl,subprocess,traceback,tempfile,ctypes as ct
from pathlib import Path
D=out(300)
PLAN=REPO/'research/protocols/20261222_alchemy_nested.md'
AUDIT=REPO/'research/evidence/20261222_program/audit_297.cpp'
G=128
METH=('Eight','Pair','Known')
KEYS=(*METH,'pair_gain','remaining','total','positive')
SEEDS=(2026560299,2026570299)
BS=2026590299
JOBS=list(itertools.product(SPLITS,range(G)))
MASKS=np.array([255]+[1<<i for i in range(8)]+[(1<<i)|(1<<j) for i,j in itertools.combinations(range(8),2)],np.int32)
def dst(sp,i):return raw(300,i,'Nested',sp)
def log(msg):
    line=time.strftime('%F %T KST | E300 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),AUDIT,P/'adaptive_inventory.cpp',P/'alchemy_bound.py',
           P/'fixed_trial.py',P/'shape_publish.py',P/'official_bank.py',v/'symbolic_alchemy.py',
           v/'types/graphs.py',v/'types/stones_and_potions.py']
    return dict(experiment_id='E300',baseline='Eight',comparison_suite='alchemy_nested',
        comparison_variable='initial_information',methods=METH,seeds=[300],eval_seed=SEEDS,
        permutation_seed=2026580299,bootstrap_seed=BS,K=10,H=20,groups=G,trials_per_split=G,
        retained_history=False,attempt=1,protocol=digest(PLAN),training_budget='CPU 0 updates',
        tags=['E300','alchemy-nested','icrl-comparison'],primary='OOD Pair minus Eight',
        threshold=.5,expected=len(JOBS),trigger='256 dual checked independent draws',
        evaluation_protocol='offline nested information on tenth inventory only',template='paired intervals, cells, links',
        sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(300):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)
def solver(cpp,name):
    with tempfile.TemporaryDirectory() as tmp:
        lib=tmp+'/dp.so'
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(cpp),'-o',lib],check=True)
        fn=getattr(ct.CDLL(lib),name)
        fn.argtypes=[ct.c_void_p]*4+[ct.c_int]+[ct.c_void_p]*2
        fn.restype=None
    def solve(w):
        arr=[np.ascontiguousarray(w[k],np.int32) for k in ('moves','pay','stones','pots')]
        assert [x.shape for x in arr]==[(8,8,6),(8,),(3,),(12,)]
        val=np.empty(len(MASKS),np.int32)
        fn(*[x.ctypes.data for x in arr],len(val),MASKS.ctypes.data,val.ctypes.data)
        return val
    return solve
def calc(v):
    assert v.shape==(37,)
    e=v[0]/8
    f=v[1:9].mean()
    a=v[9:].mean()/2
    assert 0<=e<=a<=f<=45
    for (x,y),q in zip(itertools.combinations(v[1:9],2),v[9:]):assert 0<=q<=x+y
    return np.array([e,a,f,a-e,f-a,f-e,float(a>e)])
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
        ids=np.random.default_rng(2026580299+1000*k+i).choice(48,8,replace=False)
        assert len(np.unique(r['obs'][:8],axis=0))==8
        yield sp,i,dict(protocol=digest(PLAN),source=seed,index=i,split=sp,obs=r['obs'],pay=r['pay'],
                    stones=r['stones'][-1],pots=r['pots'][-1],moves=m[ids],world=z[ids],ids=ids,masks=MASKS)
def aggregate(rows):
    stats={}
    for k,sp in enumerate(SPLITS):
        x=np.stack([rows[sp,i] for i in range(G)])
        ix=np.random.default_rng(BS+k).integers(G,size=(10000,G))
        lo,hi=np.quantile(x[ix].mean(1),[.025,.975],axis=0)
        stats[sp]={key:dict(mean=m,lo=l,hi=h) for key,m,l,h in zip(KEYS,x.mean(0),lo,hi)}
    return stats
def decide(t):
    a=t['OOD']['pair_gain']
    if a['mean']>=.5 and a['lo']>0 and t['ID']['pair_gain']['mean']>0:return 'partial-information value candidate · review observability'
    if a['hi']<.5:return 'below threshold · partial information under the practical size'
    return 'on hold · partial-information value uncertain'
def publish(rows):
    t=aggregate(rows)
    write(D/'statistics.json',**t)
    dec=decide(t)
    rules=PLAN.read_text().split('## Conditions')[1].split('## Verdict')[0].strip()
    lines=['# E300 · Value of partial information on the same Alchemy inventory · offline diagnostic','',dec,'',
           'pair_gain is Pair−Eight, remaining is Known−Pair, total is Known−Eight, positive is the fraction with Pair−Eight positive. Only the registered dynamic-programming computation was run. No training or policy rollouts. Paired 95% intervals per group, 10,000 resamples. [Full per-group table](E300/cells.md)','',
           rules,'','|Split|Metric|Mean|95% interval|','|---|---|---:|---|']
    for sp in SPLITS:
        for k,v in t[sp].items():
            lines.append(f"|{sp}|{k}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|")
    long=['# E300 · Per-group values','',rules,'','|Split|Group|Generation seed|'+'|'.join(KEYS)+'|','|---|---|---|'+'---:|'*len(KEYS)]
    for sp,i in JOBS:
        with np.load(dst(sp,i)) as f:seed=int(f['source'])
        long.append(f'|{sp}|{i}|{seed}|'+''.join(f'{x:.6f}|' for x in rows[sp,i]))
    (D/'cells.md').write_text('\n'.join(long)+'\n')
    jobs=[]
    for m in METH:
        row={}
        for sp in SPLITS:
            row[sp+'/value']=t[sp][m]['mean']
            if m=='Pair':row.update({sp+'/'+k:t[sp][k]['mean'] for k in KEYS[3:]})
        md,vals=package('E300','Alchemy nested','Eight',m,300,[row],eval_seed=list(SEEDS),K=10,H=20,
            history='no history, diagnostic only',trials_per_split=G,rules=rules)
        md['config'].update(comparison_suite='alchemy_nested',comparison_variable='initial_information')
        jobs.append((md,vals))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E300',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
    log(dec)
def pipeline():
    guard(True)
    primary=solver(P/'adaptive_inventory.cpp','adaptive')
    audit=solver(AUDIT,'audit')
    rows={}
    for sp,i,w in generate():
        target=dst(sp,i)
        if not target.exists():
            v=primary(w)
            np.testing.assert_array_equal(v,audit(w))
            write(target,**w,values=v,metrics=calc(v))
        with np.load(target) as f:
            for k,a in w.items():np.testing.assert_array_equal(f[k],a)
            val=calc(f['values'])
            np.testing.assert_array_equal(val,f['metrics'])
            rows[sp,i]=val
        if (i+1)%16==0:log(f'{sp} {i+1}/{G} groups checked')
    guard(True)
    assert set((ROOT/'raw').glob('E300-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E300','E300')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E300-*.npz'))
        cfg=meta()
        assert D.is_dir() and not any(D.iterdir())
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
