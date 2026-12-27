"""E362. Public predictive check for strict first-action disagreements."""
import fcntl, itertools, json, os, subprocess, sys, time, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from fixed_trial import REPO, ROOT, P, read, digest, write, raw, out, paused, SPLITS
from shape_publish import report, package

D=out(362)
PLAN=REPO/'research/protocols/20261222_alchemy_mass.md'
N,BATCH=2048,32
SEEDS=(2040710000,2040720000)
BS=2040740000
METH=("Official","Mix","Flat")
KEYS=(*METH,"mix_gain","flat_gain","switch","versions","obs_count")
JOBS=list(itertools.product(SPLITS,range(N//BATCH)))
def dst(sp,i):return raw(362,i,'Mass',sp)
def log(msg):
    line=time.strftime('%F %T KST | E362 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)

def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),P/'alchemy_public_ties.py',P/'alchemy_feedback.py',
           P/'official_bank.py',P/'fixed_trial.py',P/'shape_publish.py',
           v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    return dict(experiment_id='E362',baseline='Official',comparison_suite='alchemy_mass',
        comparison_variable='public_prior',methods=METH,seeds=[362],eval_seed=SEEDS,
        bootstrap_seed=BS,K=10,H=20,groups=N,trials_per_split=N,retained_history=True,
        attempt=1,protocol=digest(PLAN),training_budget='CPU 0 updates',
        tags=['E362','alchemy-mass','icrl-comparison'],primary="OOD Mix minus Official conditional log probability on strict first disagreements",
        threshold=.05,id_floor=-.02,min_switches=20,expected=len(JOBS),trigger='128 checked arrays, 4096 new draws',
        evaluation_protocol='offline fixed sequences in second inventory given first inventory probes',
        template='paired intervals, cells, links',sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(362):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)

# Each code represents up to three slot-colour decisions, zero is terminal.
TRIPLES=np.stack(np.unravel_index(np.arange(19**3),(19,)*3),axis=1)
TRIPLES=TRIPLES[((TRIPLES[:,:2]!=0)|(TRIPLES[:,1:]==0)).all(1)]
CODES=TRIPLES@np.array([361,19,1])
USED=np.stack([((TRIPLES>0)&((TRIPLES-1)%6==c)).sum(1) for c in range(6)],1)

def weights(w):
    # 9216 units of official mass, 5232 flat units before conditioning.
    return np.stack([w,109*w+192,np.ones_like(w)]).astype(np.int64)

def allowed(moves,views,pos,pots):
    seen=views[np.arange(len(pos))[:,None],pos]
    assert (seen==seen[0]).all()
    valid=np.ones(19,bool)
    for i in range(18):
        j,c=divmod(i,6)
        valid[i+1]=seen[0,j] not in seen[0,:j] and np.any(
            moves[np.arange(len(pos)),pos[:,j],c]!=pos[:,j])
    return valid[TRIPLES[:,0]]&(USED<=np.bincount(pots,minlength=6)).all(1)

def simulate(moves,views,pos,actions,observe=False):
    n=len(pos)
    x=np.repeat(pos[:,None,:],len(actions),axis=1)
    row=np.arange(n)[:,None]
    if observe:signals=np.zeros((n,len(actions)),np.int32)
    for step in actions.T:
        col=np.flatnonzero(step)
        j,c=divmod(step[col]-1,6)
        dest=moves[row,x[:,col,j],c]
        x[:,col,j]=dest
        if observe:
            signals*=81
            signals[:,col]+=views[row,dest]+1
    return signals if observe else x

def best_sequences(pay,moves,weight,views,pos,pots):
    valid=allowed(moves,views,pos,pots)
    codes=CODES[valid]
    actions=TRIPLES[valid]
    values=[]
    # Bound peak resident memory for especially ambiguous histories.
    stride=max(1,100000//len(pos))
    for i in range(0,len(actions),stride):
        x=simulate(moves,views,pos,actions[i:i+stride])
        values.append(weight@pay[x].sum(2))
    objective=np.concatenate(values,1)
    opt=objective==objective.max(1,keepdims=True)
    keep=opt.any(0)
    return codes[keep],opt[:,keep]

def audit_optima(pay,moves,weight,views,pos,pots):
    from alchemy_public_ties import lookup
    # Independent two-loop enumeration, append all legal final actions.
    w=np.arange(len(pos))
    totals={}
    for a in range(19):
        after=pos.copy()
        counts=np.bincount(pots,minlength=6)
        if a:
            j,c=divmod(a-1,6)
            if not counts[c] or pos[0,j] in pos[0,:j]:continue
            after[:,j]=moves[w,pos[:,j],c]
            if np.array_equal(after,pos):continue
            counts[c]-=1
        else:counts[:]=0
        for b in range(19):
            last=after.copy()
            left=counts.copy()
            if b:
                j,c=divmod(b-1,6)
                if not left[c]:continue
                last[:,j]=moves[w,last[:,j],c]
                left[c]-=1
            else:left[:]=0
            q=weight@lookup(pay,moves,last,left)
            for t in np.flatnonzero(q[0]>=0):
                totals[361*a+19*b+t]=q[:,t]
    y=np.stack(list(totals.values()),1)
    top=y==y.max(1,keepdims=True)
    return np.array(list(totals))[top.any(0)],top[:,top.any(0)]

def design(codes,opt):
    first=codes//361
    rows=[]
    for mask in opt[:2]:
        count=np.bincount(first[mask],minlength=19)
        assert count.sum()
        rows.append(mask/np.maximum(count[first],1)/np.count_nonzero(count))
    switch=not np.intersect1d(first[opt[0]],first[opt[1]]).size
    return np.mean(rows,axis=0),switch

def summarize(codes,opt,matched,mass):
    q,switch=design(codes,opt)
    assert np.all(matched>0) and np.all(matched<=mass[:,None]) and np.isclose(q.sum(),1)
    logp=np.log(matched/mass[:,None])@q
    return np.r_[logp,logp[1:]-logp[0],switch,mass[2],np.count_nonzero(q)]

def evaluate(prior,r,audit):
    from alchemy_public_ties import observe
    view,hist,start=observe(prior,r)
    moves,w,views,pos=prior.condition(hist,r['pots'][0],start)
    weight=weights(w)
    args=(prior.pay,moves,weight,views,pos,r['pots'][1])
    codes,opt=best_sequences(*args)
    if audit:
        ref,flags=audit_optima(*args)
        assert np.array_equal(codes,ref) and np.array_equal(opt,flags)
    act=np.stack(np.unravel_index(codes,(19,)*3),1)
    obs=simulate(moves,views,pos,act,True)
    # True world is only used after selection, for scoring and auditing.
    idx=np.flatnonzero((views==view).all(1)&(moves==r['moves']).all((1,2)))
    assert len(idx)==1 and np.array_equal(pos[idx[0]],r['stones'][1])
    actual=obs[idx[0]]
    matched=weight@(obs==actual)
    mass=weight.sum(1)
    assert np.allclose(mass[1],109*mass[0]+192*mass[2])
    x=summarize(codes,opt,matched,mass)
    return dict(history=hist,start=start,codes=codes,opt=opt.T,actual=actual,matched=matched.T,
                verified=audit,mass=mass,metrics=x,**{k:r[k][:2] if k in ('stones','pots') else r[k] for k in r})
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
        offsets=np.cumsum([0]+[len(x['codes']) for x in rows])
        ragged=('codes','opt','actual','matched')
        write(path,offsets=offsets,source=seeds,protocol=digest(PLAN),split=sp,
              **{key:(np.concatenate if key in ragged else np.stack)([a[key] for a in rows]) for key in rows[0]})
    with np.load(path) as data:
        assert np.array_equal(data['source'],seeds) and data['protocol']==digest(PLAN) and data['split']==sp
        assert np.array_equal(data['verified'],np.arange(BATCH)==0)
        x=data['metrics']
        offsets,codes,opt,hits=data['offsets'],data['codes'],data['opt'],data['matched']
        assert x.shape==(BATCH,len(KEYS)) and offsets[-1]==len(codes)==len(opt)==len(hits)==len(data['actual'])
        for i,mass in enumerate(data['mass']):
            sec=slice(offsets[i],offsets[i+1])
            np.testing.assert_allclose(summarize(codes[sec],opt[sec].T,hits[sec].T,mass),x[i],atol=1e-11,rtol=0)
        return (sp,j),x

def aggregate(rows):
    t={}
    for k,sp in enumerate(SPLITS):
        x=np.concatenate([rows[sp,j] for j in range(N//BATCH)])
        rng=np.random.default_rng(BS+k)
        bs=[]
        for _ in range(40):
            ar=rng.integers(N,size=(250,N),dtype=np.int32)
            z=x[ar]
            count=z[:,:,5].sum(1)
            conditional=(z[:,:,5]*z[:,:,3]).sum(1)/np.maximum(1,count)
            conditional[count==0]=np.nan
            bs.append(np.column_stack([z.mean(1),conditional]))
        samples=np.concatenate(bs)
        cond=x[x[:,5]==1,3]
        t[sp]={}
        for name,mean,col in zip((*KEYS,'conditional'),[*x.mean(0),cond.mean() if len(cond) else None],samples.T):
            valid=col[np.isfinite(col)]
            lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (None,None)
            t[sp][name]=dict(mean=mean,lo=lo,hi=hi,excluded=len(col)-len(valid))
    return t

def decide(t):
    rate=t['OOD']['switch']
    idgain=t['ID']['mix_gain']
    c=t['OOD']['conditional']
    if rate['hi']<.05 or idgain['hi']<=-.02:call='practical size below threshold'
    elif N*rate['mean']<20:call='on hold'
    elif c['hi']<=0:call='practical size below threshold'
    elif rate['mean']>=.05 and c['lo']>0 and idgain['lo']>-.02:call='supported'
    else:call='on hold'
    return 'public-reaction prediction of the mixture prior at the first-action branch '+call

def publish(rows):
    t=aggregate(rows)
    write(D/'statistics.json',**t)
    dec=decide(t)
    rules=PLAN.read_text().split('## Conditions')[1].split('## Verdict')[0].strip()
    lines=['# E362 · First action and reaction-sequence prediction in Alchemy · offline diagnostic','',dec,'',rules,'',
           '10,000 paired resamples of 2,048 per split. [All draws](E362/cells.md). Log-probability (nat) of the observation sequence per method; mix_gain and flat_gain are differences from Official, switch is the fraction where the first-action sets do not overlap, conditional is mix_gain in those cases. versions is the number of remaining hypotheses, obs_count is the number of unique sequences used for scoring.','',
           PLAN.read_text().split('## Verdict')[1].strip().split('\n\n')[0],'',
           '|Split|Metric|Mean|95% interval|Excluded resamples|','|---|---|---:|---|---:|']
    for sp in SPLITS:
        for k,v in t[sp].items():
            if v['mean'] is None:
                lines.append(f'|{sp}|{k}|[unverified]|[unverified]|10000|')
            else:
                lines.append(f"|{sp}|{k}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|{v['excluded']}|")
    cells=['# E362 · Per-draw values','',rules,'','|Split|Generation seed|'+'|'.join(KEYS)+'|','|---|---|'+'---:|'*len(KEYS)]
    for sp,j in JOBS:
        for i,row in enumerate(rows[sp,j]):
            s=SEEDS[SPLITS.index(sp)]+BATCH*j+i
            cells.append(f'|{sp}|{s}|'+''.join(f'{x:.6f}|' for x in row))
    (D/'cells.md').write_text('\n'.join(cells)+'\n')
    jobs=[]
    for m in METH:
        vals={sp+'/logp':t[sp][m]['mean'] for sp in SPLITS}
        if m=='Mix':
            vals.update({sp+'/'+k:v['mean'] for sp in SPLITS for k,v in t[sp].items() if k not in METH and v['mean'] is not None})
        md,series=package('E362','Alchemy mass','Official',m,362,[vals],eval_seed=list(SEEDS),K=10,H=20,
            history='first inventory probes retained for second query',trials_per_split=N,rules=rules,bootstrap_seed=BS,attempts=1)
        md['config'].update(comparison_suite='alchemy_mass',comparison_variable='public_prior')
        jobs.append((md,series))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E362',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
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
    assert set((ROOT/'raw').glob('E362-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:
        traceback.print_exc()
        log('W&B sync error. The verification report is published and only the missing records are recovered.')
    guard(True)
    from finalize import finalize
    finalize('E362','E362')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E362-*.npz'))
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
