"""E341. Nested information sets at fixed inventory. CPU structural calculation."""
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from shape_publish import report,package
from alchemy_bound import codes
import numpy as np
import itertools,time,json,os,sys,fcntl,subprocess,traceback,tempfile,ctypes as ct
from pathlib import Path
D=out(341)
PLAN=REPO/'research/protocols/20261222_alchemy_fullset.md'
AUDIT=P/'fullset_audit.cpp'
G=64
METH=('All48','Eight','Known')
KEYS=(*METH,'group_gain','remaining','total','positive')
SEEDS=(2038610000,2038620000)
BS=2038640000
JOBS=list(itertools.product(SPLITS,range(G)))
MASKS=np.array([(1<<48)-1]+[255<<(8*j) for j in range(6)]+[1<<j for j in range(48)],np.uint64)
def dst(sp,i):return raw(341,i,'Fullset',sp)
def log(msg):
    line=time.strftime('%F %T KST | E341 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),AUDIT,P/'fullset_plan.cpp',P/'alchemy_bound.py',
           P/'fixed_trial.py',P/'shape_publish.py',P/'official_bank.py',v/'symbolic_alchemy.py',
           v/'types/graphs.py',v/'types/stones_and_potions.py']
    return dict(experiment_id='E341',baseline='All48',comparison_suite='alchemy_fullset',
        comparison_variable='initial_rule_support',methods=METH,seeds=[341],eval_seed=SEEDS,
        permutation_seed=2038630000,bootstrap_seed=BS,K=10,H=20,groups=G,trials_per_split=G,
        retained_history=False,attempt=1,protocol=digest(PLAN),training_budget='CPU 0 updates',
        tags=['E341','alchemy-fullset','icrl-comparison'],primary='OOD Known minus All48 with nested Eight control',
        threshold=.5,expected=len(JOBS),trigger='128 dual checked independent draws',
        evaluation_protocol='offline nested information on tenth inventory only',template='paired intervals, cells, links',
        sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(341):raise SystemExit(8)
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
        assert [x.shape for x in arr]==[(48,8,6),(8,),(3,),(12,)]
        for t,limit in [(arr[0],8),(arr[2],8),(arr[3],6)]:
            assert t.min()>=0 and t.max()<limit
        assert arr[1].max()==15
        val=np.empty(len(MASKS),np.int32)
        fn(*[x.ctypes.data for x in arr],len(val),MASKS.ctypes.data,val.ctypes.data)
        return val
    return solve
def calc(v):
    assert v.shape==(55,) and v.dtype==np.int32
    assert np.all(v[7:]>=0) and np.all(v[7:]<=45)
    assert 0<=v[0]<=v[1:7].sum() and (v[1:7]>=0).all()
    assert (v[1:7]<=v[7:].reshape(6,8).sum(1)).all()
    all48,e,f=np.array([v[0],v[1:7].sum(),v[7:].sum()])/48
    return np.array([all48,e,f,e-all48,f-e,f-all48,float(f>all48)])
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
        ids=np.random.default_rng(2038630000+1000*k+i).permutation(48)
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
    a=t['OOD']['total']
    if (a['mean']>=.5 and a['lo']>0 and t['ID']['total']['mean']>0
            and t['OOD']['group_gain']['lo']>0 and t['OOD']['remaining']['mean']<.5):
        return 'supported · re-exploration loss over all 48 candidates and the effect of the 8-candidate prior restriction'
    if a['hi']<.5:return 'below threshold · re-exploration loss under the practical size even with 48 candidates'
    return 'on hold · re-exploration loss or candidate restriction effect uncertain'
def publish(rows):
    t=aggregate(rows)
    write(D/'statistics.json',**t)
    dec=decide(t)
    rules=PLAN.read_text().split('## Conditions')[1].split('## Verdict')[0].strip()
    lines=['# E341 · Re-exploration cost under the full Alchemy potion rules · offline diagnostic','',dec,'',
           'group_gain is Eight−All48, remaining is Known−Eight, total is Known−All48, positive is the fraction with total positive. Only the registered dynamic-programming computation was run. No training or policy rollouts. Paired 95% intervals per group, 10,000 resamples. [Full per-group table](E341/cells.md)','',
           rules,'','|Split|Metric|Mean|95% interval|','|---|---|---:|---|']
    for sp in SPLITS:
        for k,v in t[sp].items():
            lines.append(f"|{sp}|{k}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|")
    long=['# E341 · Per-group values','',rules,'','|Split|Group|Generation seed|'+'|'.join(KEYS)+'|','|---|---|---|'+'---:|'*len(KEYS)]
    for sp,i in JOBS:
        with np.load(dst(sp,i)) as f:seed=int(f['source'])
        long.append(f'|{sp}|{i}|{seed}|'+''.join(f'{x:.6f}|' for x in rows[sp,i]))
    (D/'cells.md').write_text('\n'.join(long)+'\n')
    jobs=[]
    for m in METH:
        row={}
        for sp in SPLITS:
            row[sp+'/value']=t[sp][m]['mean']
            if m=='Known':row.update({sp+'/'+k:t[sp][k]['mean'] for k in KEYS[3:]})
        md,vals=package('E341','Alchemy fullset','All48',m,341,[row],eval_seed=list(SEEDS),K=10,H=20,
            history='no history, diagnostic only',trials_per_split=G,rules=rules)
        md['config'].update(comparison_suite='alchemy_fullset',comparison_variable='initial_rule_support')
        jobs.append((md,vals))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E341',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
    log(dec)
def solve_one(item):
    guard()
    sp,i,w=item
    target=dst(sp,i)
    if not target.exists():
        v=primary(w)
        np.testing.assert_array_equal(v,audit(w))
        write(target,**w,values=v,metrics=calc(v))
    with np.load(target) as f:
        for k,a in w.items():np.testing.assert_array_equal(f[k],a)
        val=calc(f['values'])
        np.testing.assert_array_equal(val,f['metrics'])
    return (sp,i),val
def pipeline():
    from concurrent.futures import ThreadPoolExecutor,as_completed
    global primary,audit
    guard(True)
    primary=solver(P/'fullset_plan.cpp','adaptive')
    audit=solver(AUDIT,'audit')
    rows={}
    with ThreadPoolExecutor(6) as pool:
        pending=[pool.submit(solve_one,item) for item in generate()]
        for job in as_completed(pending):
            cell,val=job.result()
            rows[cell]=val
            if len(rows)%8==0:log(f'{len(rows)}/{len(JOBS)} checked')
    assert set(rows)==set(JOBS)
    guard(True)
    assert set((ROOT/'raw').glob('E341-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E341','E341')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E341-*.npz'))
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
