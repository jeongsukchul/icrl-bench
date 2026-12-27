"""E382. Transfer of older public reactions to different one-pour choices."""
import fcntl, itertools, json, os, subprocess, sys, time, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from fixed_trial import REPO, ROOT, P, read, digest, write, raw, out, paused, SPLITS
from shape_publish import report, package

D=out(382)
PLAN=REPO/'research/protocols/20261223_alchemy_older.md'
N,BATCH=4096,32
SEEDS=(2041710000,2041720000)
BS=2041740000
METH=('Recent','Exact','Changed','Full')
KEYS=(*METH,'gain','null_gain','exact_gain','changed_gain','all_gain','strict','strict_null',
      'loss','loss_null','ties','ties_null',*('versions_'+m for m in METH))
JOBS=list(itertools.product(SPLITS,range(N//BATCH)))
def dst(sp,i):return raw(382,i,'Older',sp)
def log(msg):
    line=time.strftime('%F %T KST | E382 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)

def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),P/'alchemy_public_ties.py',P/'alchemy_feedback.py',
           P/'official_bank.py',P/'fixed_trial.py',P/'shape_publish.py',P/'test_alchemy_older_382.py',
           v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    return dict(experiment_id='E382',baseline='Exact',comparison_suite='alchemy_older',
        comparison_variable='older_constraints',methods=METH,seeds=[382],eval_seed=SEEDS,
        bootstrap_seed=BS,K=10,H=20,groups=N,trials_per_split=N,retained_history=True,
        attempt=1,protocol=digest(PLAN),training_budget='CPU 0 updates',
        tags=['E382','alchemy-older','icrl-comparison'],primary='OOD Full minus Exact, then Full minus Changed',
        threshold=.05,min_switches=20,expected=len(JOBS),trigger='256 checked arrays, 8192 new draws',
        evaluation_protocol='offline one pour in third inventory after two public probes of 12 actions each',
        template='paired intervals, cells, links',sha256={str(f.relative_to(REPO)):digest(f) for f in files})

def guard(full=False):
    if paused(382):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)

def evidence(first,colors,start,available):
    direct=np.isin(first[:12],start)&np.isin(colors,available)
    return np.stack([np.zeros(12,bool),direct,direct|(first[:12]!=first[3:]),np.ones(12,bool)])

def choose(p,h,pots,q):
    from alchemy_public_ties import lookup
    m,w,v,st=p.condition(h[1],pots[1],q)
    matches=v[:,:,None]==h[0]
    decoded=matches.argmax(1)
    possible=matches.any(1).all(1)
    agrees=m[np.arange(len(w))[:,None],decoded[:,:12],pots[0]]==decoded[:,3:]
    constraints=evidence(h[0],pots[0],q,pots[2])
    ok=possible[None,:]&np.all(~constraints[:,None,:]|agrees,axis=2)
    counts=ok.sum(1)
    assert counts[-1]>0 and np.all(np.diff(counts)<=0)
    points=lookup(p.pay,m,st,np.bincount(pots[2],minlength=6))
    totals=(ok*w)@points
    return totals==totals.max(1,keepdims=True),counts

def summarize(opt,counts,actual):
    assert opt.shape==(4,19) and opt.any(1).all() and (actual[opt.any(0)]>=0).all()
    val=(opt@actual)/opt.sum(1)
    diff=val[3]-val[1:3]
    return np.r_[val,diff,val[1]-val[0],val[2]-val[1],val[3]-val[0],
                 ~(opt[1:3]&opt[3]).any(1),diff< -1e-9,abs(diff)<1e-9,counts]

def evaluate(p,r):
    from alchemy_public_ties import observe,lookup
    _,a,_=observe(p,r)
    _,b,q=observe(p,dict(r,stones=r['stones'][1:],pots=r['pots'][1:]))
    h=np.stack([a,b]); pots=r['pots'][:3]
    opt,counts=choose(p,h,pots,q)
    actual=lookup(r['pay'].clip(min=0),r['moves'][None],r['stones'][2:3],np.bincount(pots[2],minlength=6))[0]
    return dict(world=r['world'],moves=r['moves'],pay=r['pay'],obs=r['obs'],stones=r['stones'][:3],
                pots=pots,history=h,start=q,opt=opt,versions=counts,actual=actual,metrics=summarize(opt,counts,actual))

def verify(p,r):
    # Rebuild the public record and optimize under all compatible perceptions
    # by filtering rotation and transition-table indices directly.
    labels=[p.tokens.index(tuple(np.rint(t[:4]*[1,1,1,3]).astype(int))) for t in r['obs'][:8]]
    h=r['history']; q=r['start']; pots=r['pots']
    for j in range(2):
        stones=list(r['stones'][j])
        history=[labels[t] for t in stones]
        for i,c in enumerate(pots[j]):
            stones[i%3]=r['moves'][stones[i%3],c]
            history.append(labels[stones[i%3]])
        assert history==list(h[j])
    assert list(q)==[labels[t] for t in r['stones'][2]]
    acts=[(s,c) for s in range(3) for c in sorted(set(pots[2]))]
    ids=[0]+[1+6*s+c for s,c in acts]
    old=[(x,c,y) for x,c,y in zip(h[0],pots[0],h[0,3:])]
    masks=np.array([[True,x in q and c in pots[2],(x in q and c in pots[2]) or x!=y,True]
                    for x,c,y in old]).T
    masks[0]=False
    slots,cols=np.array(acts).T
    total=np.zeros((4,len(ids)),np.int64); num=np.zeros(4,int)
    for inv in p.inv.T:
        if min(inv[np.r_[h.ravel(),q]])<0:continue
        ok=np.ones(len(p.moves),bool)
        for x,c,y in zip(h[1],pots[1],h[1,3:]):
            ok&=p.moves[:,inv[x],c]==inv[y]
        choices=np.where(ok)[0]
        if not len(choices):continue
        good=np.ones((4,len(choices)),bool)
        for j,(x,c,y) in enumerate(old):
            good[masks[:,j]] &= p.moves[choices,inv[x],c]==inv[y]
        num+=good.sum(1)
        state=inv[q[slots]]
        delta=p.pay[p.moves[choices[:,None],state,cols]]-p.pay[state]
        total[:,1:]+=(good*p.mass[choices])@delta
    assert (num==r['versions']).all()
    check=np.zeros((4,19),bool); check[:,ids]=total==total.max(1,keepdims=True)
    assert np.array_equal(check,r['opt'])
    a=np.full(19,-1)
    for code in ids:
        st=r['stones'][2].copy()
        if code:
            s,c=divmod(code-1,6)
            st[s]=r['moves'][st[s],c]
        a[code]=sum(max(0,r['pay'][n]) for n in st)
    assert np.array_equal(a,r['actual'])
    np.testing.assert_array_equal(summarize(check,num,a),r['metrics'])

def setup():
    global prior
    import alchemy_public_ties as public
    public.setup()
    prior=public.prior

def batch(sp,j):
    from official_bank import tables,native
    guard()
    path=dst(sp,j)
    k=SPLITS.index(sp)
    seeds=SEEDS[k]+j*BATCH+np.arange(BATCH)
    level='rotation_and_'+('bottleneck3' if k else 'random_bottleneck')
    if not path.exists():
        rows=[]
        for s in seeds:
            guard()
            rows.append(evaluate(prior,tables(native(level,s))))
        write(path,source=seeds,protocol=digest(PLAN),split=sp,
              **{key:np.stack([a[key] for a in rows]) for key in rows[0]})
    with np.load(path) as data:z=dict(data)
    assert np.array_equal(z['source'],seeds) and z['protocol']==digest(PLAN) and z['split']==sp
    assert z['metrics'].shape==(BATCH,len(KEYS))
    for i in range(BATCH):
        verify(prior,{k:v[i] for k,v in z.items() if v.ndim})
    return (sp,j),z['metrics']

def aggregate(rows):
    t={}
    for k,sp in enumerate(SPLITS):
        x=np.concatenate([rows[sp,j] for j in range(N//BATCH)])
        ids=np.random.default_rng(BS+k).integers(N,size=(10000,N),dtype=np.int32)
        t[sp]={}
        for name,col in zip(KEYS,x.T):
            lo,hi=np.quantile(np.concatenate([col[part].mean(1) for part in np.split(ids,40)]),[.025,.975])
            t[sp][name]=dict(mean=float(col.mean()),lo=float(lo),hi=float(hi))
    return t

def decide(t):
    def call(key):
        o=t['OOD'][key]
        if t['OOD']['strict' if key=='gain' else 'strict_null']['mean']*N<20:return 'on hold'
        if o['hi']<.05:return 'practical size below threshold'
        if o['mean']>=.05 and min(o['lo'],t['ID'][key]['mean'])>0:return 'supported'
        return 'on hold'
    x=call('gain')
    y=call('null_gain') if x=='supported' else 'test not entered'
    return f'value of past reactions beyond the same state and color {x} · value of additional no-change reactions {y}'

def publish(rows):
    t=aggregate(rows)
    write(D/'statistics.json',**t)
    for sp in SPLITS:
        for key,col in zip(KEYS,np.concatenate([rows[sp,j] for j in range(N//BATCH)]).T):
            assert abs(t[sp][key]['mean']-float(sum(col)/N))<1e-10
    dec=decide(t)
    rules=PLAN.read_text().split('## Conditions')[1].split('## Verdict')[0].strip()
    lines=['# E382 · Third inventory and older indirect reactions in Alchemy · offline diagnostic','',dec,'',rules,'',
           '10,000 paired resamples of 4,096 per split. [All draws](E382/cells.md). Restricted score differences: gain Full−Exact, null_gain Full−Changed, exact_gain Exact−Recent, changed_gain Changed−Exact, all_gain Full−Recent. strict is the fraction where the best action sets do not overlap; loss and ties are the fractions with an actual score drop and with ties. _null refers to Full−Changed, the rest to Full−Exact. versions is the number of remaining hypotheses.', '',
           PLAN.read_text().split('## Verdict')[1].strip().split('\n\n')[0],'',
           '|Split|Metric|Mean|95% interval|','|---|---|---:|---|']
    for sp in SPLITS:
        for k,v in t[sp].items():
            lines.append(f"|{sp}|[heuristic] {k}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|")
    cells=['# E382 · Per-draw values','',rules,'','|Split|Generation seed|'+'|'.join('[heuristic] '+k for k in KEYS)+'|','|---|---|'+'---:|'*len(KEYS)]
    for sp,j in JOBS:
        for i,row in enumerate(rows[sp,j]):
            s=SEEDS[SPLITS.index(sp)]+BATCH*j+i
            cells.append(f'|{sp}|{s}|'+''.join(f'{x:.6f}|' for x in row))
    (D/'cells.md').write_text('\n'.join(cells)+'\n')
    jobs=[]
    for m in METH:
        vals={sp+'/value':t[sp][m]['mean'] for sp in SPLITS}
        if m=='Full':
            vals.update({sp+'/'+k:v['mean'] for sp in SPLITS for k,v in t[sp].items() if k not in METH})
        md,series=package('E382','Alchemy older','Exact',m,382,[vals],eval_seed=list(SEEDS),K=10,H=20,
            history='first two inventories retained for third query',trials_per_split=N,rules=rules,bootstrap_seed=BS,attempts=1)
        md['config'].update(comparison_suite='alchemy_older',comparison_variable='older_constraints')
        jobs.append((md,series))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E382',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
    log(dec)

def pipeline():
    guard(True)
    rows={}
    with ProcessPoolExecutor(6,initializer=setup) as pool:
        pending=[pool.submit(batch,*j) for j in JOBS]
        for job in as_completed(pending):
            cell,val=job.result()
            rows[cell]=val
            if len(rows)%4==0:log(f'{len(rows)}/{len(JOBS)} checked')
    assert set(rows)==set(JOBS)
    guard(True)
    assert set((ROOT/'raw').glob('E382-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:
        traceback.print_exc()
        log('W&B sync error. The verification report is published and only the missing records are recovered.')
    guard(True)
    from finalize import finalize
    finalize('E382','E382')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E382-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        guard(True)
        assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
        from length_finish import pending,publish as send
        send([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
