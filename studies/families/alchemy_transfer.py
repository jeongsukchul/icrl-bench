"""E376. Test immediate filtering against delayed filtering and point estimates without color reuse."""
import fcntl, itertools, json, os, subprocess, sys, time, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from fixed_trial import REPO, ROOT, P, read, digest, write, raw, out, paused, SPLITS
from shape_publish import report, package

D=out(376)
PLAN=REPO/'research/protocols/20261223_alchemy_transfer.md'
N,BATCH=8192,32
SEEDS=(2041210000,2041220000)
BS=2041240000
METH=('Late','Full','Point','Pool')
KEYS=(*METH,'gain','point','pool','mixture','strict_contribution','null','spare',
      'strict','strict_point','multiple','strict_pool','loss','point_loss')
JOBS=list(itertools.product(SPLITS,range(N//BATCH)))
def dst(sp,i):return raw(376,i,'Transfer',sp)
def log(msg):
    line=time.strftime('%F %T KST | E376 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)

def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,P/'alchemy_replan.py',P/'alchemy_persistence.py',P/'alchemy_mass.py',Path(__file__),P/'alchemy_public_ties.py',P/'alchemy_feedback.py',
           P/'official_bank.py',P/'fixed_trial.py',P/'shape_publish.py',
           v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    return dict(experiment_id='E376',baseline='Late',comparison_suite='alchemy_transfer',
        comparison_variable='cross_color_update',methods=METH,seeds=[376],eval_seed=SEEDS,
        bootstrap_seed=BS,K=10,H=20,groups=N,trials_per_split=N,retained_history=True,
        attempt=1,protocol=digest(PLAN),training_budget='CPU 0 updates',
        tags=['E376','alchemy-transfer','icrl-comparison'],primary="OOD Full minus Late, then Full minus Point",
        threshold=.05,min_switches=20,expected=len(JOBS),trigger='512 checked arrays, 16384 new draws',
        evaluation_protocol='offline cross-color filtering with no reuse in second inventory given first inventory probes',
        template='paired intervals, cells, links',sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(376):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)

from alchemy_replan import objectives,EPS,NO_ABA,CODES,first_scores,first_choices,continuation

def branch(pay,moves,w,views,pos,truth,a,tails,audit):
    if a==0:
        return np.r_[np.repeat(pay[pos[truth]].sum(),4),np.zeros(6)]
    ids=np.arange(len(w))
    s,c=divmod(a-1,6)
    out=moves[ids,pos[:,s],c]
    signal=views[ids,out]
    full=w*(signal==signal[truth])
    null=out[truth]==pos[truth,s]
    # Eliminate the color from the planned suffix before either decision.
    suffix=np.stack(divmod(tails,19))
    banned=null & (suffix>0) & ((suffix-1)%6==c)
    tails=tails[~banned.any(0)]
    assert (tails==0).any()
    before=pos.copy()
    if not null:before[:,s]=out
    # Stop and changed cases are shared. In null branches the actual state is
    # unchanged for every retained hypothesis, even when filtering is disabled.
    weights=np.stack([w if null else full,full])
    assert np.all(weights[:,truth]>0)
    actions,ix=np.unique(tails//19,return_inverse=True)
    child=np.repeat(before[:,None],len(actions),axis=1)
    obs=np.zeros(child.shape[:2],int)
    k=np.flatnonzero(actions)
    slots,colors=divmod(actions[k]-1,6)
    child[:,k,slots]=moves[ids[:,None],before[:,slots],colors]
    obs[:,k]=views[ids[:,None],child[:,k,slots]]
    end=child[:,ix,:]
    k=np.flatnonzero(tails%19)
    slots,colors=divmod(tails[k]%19-1,6)
    end[:,k,slots]=moves[ids[:,None],end[:,k,slots],colors]
    table=pay[end].sum(2)
    modes=full==full.max()
    late,now=weights@table
    pooled=table[modes].sum(0) if null else now
    def best_actions(value):
        return np.unique(ix[value==value.max()])
    def uniform(opt):
        return np.bincount(opt,minlength=len(actions))/len(opt)
    delayed,updated,peak=map(best_actions,(late,now,pooled))
    if null:
        # Average action probabilities, not plan counts, over tied MAP hypotheses.
        winners=table[modes]
        row,col=np.where(winners==winners.max(1,keepdims=True))
        optimal=np.zeros((len(winners),len(actions)),bool)
        optimal[row,ix[col]]=True
        point=(optimal/optimal.sum(1,keepdims=True)).mean(0)
        strict_point=(~optimal[:,updated].any(1)).mean()
    else:
        point=uniform(updated)
        strict_point=0.
    probs=np.stack([uniform(delayed),uniform(updated),point,uniform(peak)])
    assert np.max(np.abs(probs.sum(1)-1))<EPS
    realized=np.zeros(len(actions))
    for b in np.flatnonzero(probs.any(0)):
        cols=np.flatnonzero(ix==b)
        final=full*(obs[:,b]==obs[truth,b])
        assert final[truth]>0
        best=final@table[:,cols]
        realized[b]=table[truth,cols[best==best.max()]].mean()
    scores=probs@realized
    if audit:
        expected=continuation(pay,moves,w,views,pos,truth,a,tails)[0]
        np.testing.assert_allclose(scores[1],expected,rtol=0,atol=1e-10)
    strict=not np.intersect1d(delayed,updated).size
    strict_pool=not np.intersect1d(peak,updated).size
    assert null or np.ptp(scores)<EPS
    return np.r_[scores,null,banned.any(),strict,strict_point,null and modes.sum()>1,strict_pool]

def summarize(first,trace):
    assert first.any() and np.all(trace[~first]==0)
    rows=trace[first]
    assert (rows[:,:4]>=0).all() and (rows[:,:4]<=45+EPS).all()
    assert (rows[:,5:]<=rows[:,4:5]).all()
    single=rows[rows[:,8]==0]
    np.testing.assert_allclose(single[:,2],single[:,3],rtol=0,atol=EPS)
    late,full,point,pool=rows[:,:4].mean(0)
    return np.r_[late,full,point,pool,full-late,full-point,full-pool,pool-point,
                 ((rows[:,1]-rows[:,0])*rows[:,6]).mean(),rows[:,4:].mean(0),full<late-EPS,full<point-EPS]

def evaluate(prior,r,audit):
    from alchemy_public_ties import observe
    view,hist,start=observe(prior,r)
    moves,w,views,pos=prior.condition(hist,r['pots'][0],start)
    codes,obj=objectives(prior.pay,moves,w,views,pos,r['pots'][1],audit)
    ok=NO_ABA[np.searchsorted(CODES,codes)]
    codes=codes[ok]
    scores=first_scores(codes,obj[:,ok])
    first=first_choices(scores)[0]
    idx=np.flatnonzero((views==view).all(1)&(moves==r['moves']).all((1,2)))
    assert len(idx)==1 and np.array_equal(pos[idx[0]],r['stones'][1])
    trace=np.zeros((19,10))
    for a in np.flatnonzero(first):
        trace[a]=branch(prior.pay,moves,w,views,pos,idx[0],a,codes[codes//361==a]%361,audit)
    return dict(history=hist,start=start,scores=scores,first=first,trace=trace,
                verified=audit,versions=len(w),sequences=len(codes),metrics=summarize(first,trace),
                **{k:r[k][:2] if k in ('stones','pots') else r[k] for k in r})
def setup():
    # Restrict the vendored protobuf to computation workers.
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
            rows.append(evaluate(prior,tables(native(level,s)),bool(s==seeds[0])))
        write(path,source=seeds,protocol=digest(PLAN),split=sp,
              **{key:np.stack([a[key] for a in rows]) for key in rows[0]})
    with np.load(path) as data:
        assert np.array_equal(data['source'],seeds) and data['protocol']==digest(PLAN) and data['split']==sp
        assert np.array_equal(data['verified'],np.arange(BATCH)==0)
        x=data['metrics']
        assert x.shape==(BATCH,len(KEYS))
        for row,parts in zip(x,zip(*(data[key] for key in ('first','trace')))):
            np.testing.assert_allclose(summarize(*parts),row,atol=1e-11,rtol=0)
        return (sp,j),x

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
        if t['OOD']['strict' if key=='gain' else 'strict_point']['mean']*N<20:return 'on hold'
        if o['hi']<.05:return 'practical size below threshold'
        if o['mean']>=.05 and min(o['lo'],t['ID'][key]['mean'])>0:return 'supported'
        return 'on hold'
    x=call('gain')
    y=call('point') if x=='supported' else 'test not entered'
    return f'immediate update effect after excluding the failed color {x} · effect of integrating all hypotheses versus a single MAP {y}'

def publish(rows):
    t=aggregate(rows)
    write(D/'statistics.json',**t)
    dec=decide(t)
    rules=PLAN.read_text().split('## Conditions')[1].split('## Verdict')[0].strip()
    lines=['# E376 · Hypothesis update excluding the failed color to the end in Alchemy · offline diagnostic','',dec,'',rules,'',
           '10,000 paired resamples of 8,192 per split. [All draws](E376/cells.md). Restricted scores and differences per method. gain is Full−Late, point is Full−Point, pool is Full−Pool, mixture is Pool−Point. null is the first no-change, spare is no-change co-occurring with a spare, multiple is the mass of no-change co-occurring with multiple MAPs. strict·strict_point·strict_pool are the masses where the second optimal sets of Full and Late·Point·Pool are disjoint. strict_contribution is the contribution of strict to the total gain. loss·point_loss are the fractions of draws where Full is lower than Late·Point.','',
           PLAN.read_text().split('## Verdict')[1].strip().split('\n\n')[0],'',
           '|Split|Metric|Mean|95% interval|','|---|---|---:|---|']
    for sp in SPLITS:
        for k,v in t[sp].items():
            lines.append(f"|{sp}|[heuristic] {k}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|")
    cells=['# E376 · Per-draw values','',rules,'','|Split|Generation seed|'+'|'.join('[heuristic] '+k for k in KEYS)+'|','|---|---|'+'---:|'*len(KEYS)]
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
        md,series=package('E376','Alchemy transfer','Late',m,376,[vals],eval_seed=list(SEEDS),K=10,H=20,
            history='first inventory probes retained for second query',trials_per_split=N,rules=rules,bootstrap_seed=BS,attempts=1)
        md['config'].update(comparison_suite='alchemy_transfer',comparison_variable='cross_color_update')
        jobs.append((md,series))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E376',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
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
    assert set((ROOT/'raw').glob('E376-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:
        traceback.print_exc()
        log('W&B sync error. The verification report is published and only the missing records are recovered.')
    guard(True)
    from finalize import finalize
    finalize('E376','E376')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E376-*.npz'))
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
