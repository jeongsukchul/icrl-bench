"""E373. Replanning after public outcomes with fixed and shared first decisions."""
import fcntl, itertools, json, os, subprocess, sys, time, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from fixed_trial import REPO, ROOT, P, read, digest, write, raw, out, paused, SPLITS
from shape_publish import report, package

D=out(373)
PLAN=REPO/'research/protocols/20261223_alchemy_replan.md'
N,BATCH=8192,32
SEEDS=(2040910000,2040920000)
BS=2040940000
METH=('Pair','Joint','PairLocked','JointLocked')
KEYS=(*METH,'gain','locked_gain','interaction','switch','pred','loss','versions','sequences')
JOBS=list(itertools.product(SPLITS,range(N//BATCH)))
def dst(sp,i):return raw(373,i,'Replan',sp)
def log(msg):
    line=time.strftime('%F %T KST | E373 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)

def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,P/'alchemy_persistence.py',P/'alchemy_mass.py',Path(__file__),P/'alchemy_public_ties.py',P/'alchemy_feedback.py',
           P/'official_bank.py',P/'fixed_trial.py',P/'shape_publish.py',
           v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    return dict(experiment_id='E373',baseline='Pair',comparison_suite='alchemy_replan',
        comparison_variable='first_transition_dependence',methods=METH,seeds=[373],eval_seed=SEEDS,
        bootstrap_seed=BS,K=10,H=20,groups=N,trials_per_split=N,retained_history=True,
        attempt=1,protocol=digest(PLAN),training_budget='CPU 0 updates',
        tags=['E373','alchemy-replan','icrl-comparison'],primary="OOD Joint minus Pair under common replanning",
        threshold=.05,min_switches=20,expected=len(JOBS),trigger='512 checked arrays, 16384 new draws',
        evaluation_protocol='offline replanning and locked sequences in second inventory given first inventory probes',
        template='paired intervals, cells, links',sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(373):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)

from alchemy_persistence import objectives,EPS,TRIPLES,CODES
NO_ABA=~((TRIPLES[:,0]==TRIPLES[:,2])&(TRIPLES[:,0]>0)&
         ((TRIPLES[:,0]-1)//6==(TRIPLES[:,1]-1)//6))

def first_choices(scores):
    top=scores>=scores.max(axis=1,keepdims=True)-EPS
    shared=top.all(axis=0)
    if shared.any():
        return np.stack([shared,shared])
    top[0]&=scores[1]>=scores[1,top[0]].max()-EPS
    return top

def first_scores(codes,obj):
    table=np.full((2,19),-1.)
    for row,y in zip(table,obj[1:]):
        np.maximum.at(row,codes//361,y)
    return table

def continuation(pay,moves,w,views,pos,truth,a,tails):
    # All admissible residual plans for this first action. The true world only
    # emits the public observations and scores the chosen terminal branches.
    ids=np.arange(len(w))
    state=pos.copy()
    if not a:
        v=pay[state[truth]].sum()
        return v,v
    s,c=divmod(a-1,6)
    state[:,s]=moves[ids,state[:,s],c]
    out=views[ids,state[:,s]]
    after=w*(out==out[truth])
    assert after.sum()>0
    b,inv=np.unique(tails//19,return_inverse=True)
    col=tails%19
    child=np.repeat(state[:,None,:],len(b),axis=1)
    loc=np.flatnonzero(b)
    slot,colour=divmod(b[loc]-1,6)
    child[:,loc,slot]=moves[ids[:,None],state[:,slot],colour]
    signal=np.zeros((len(w),len(b)),int)
    signal[:,loc]=views[ids[:,None],child[:,loc,slot]]
    end=child[:,inv,:]
    change=np.flatnonzero(col)
    slot,colour=divmod(col[change]-1,6)
    end[:,change,slot]=moves[ids[:,None],end[:,change,slot],colour]
    terminal=pay[end].sum(2)
    def choose(weight,update):
        value=weight@terminal
        second=np.unique(inv[value==value.max()])
        realised=[]
        for j in second:
            group=np.where(inv==j)[0]
            if update:
                cond=weight*(signal[:,j]==signal[truth,j])
                assert cond.sum()>0
                choice=cond@terminal[:,group]
            else:choice=value[group]
            realised.append(terminal[truth,group[choice==choice.max()]].mean())
        return np.mean(realised)
    return choose(after,True),choose(w,False)

def summarize(scores,mask,actual,versions,count):
    np.testing.assert_array_equal(mask,first_choices(scores))
    assert np.all(actual[:,~mask.any(0)]==-1)
    assert np.all((actual[:,mask.any(0)]>=0)&(actual[:,mask.any(0)]<=45))
    prob=mask/mask.sum(1,keepdims=True)
    result=(actual@prob.T).ravel()
    gain,locked=result[1::2]-result[::2]
    switch=not np.array_equal(mask[0],mask[1])
    pred=(prob[1]-prob[0])@scores[1]
    assert (switch and pred>0 and not (mask[0]&mask[1]).any()) or (not switch and gain==locked==0)
    return np.r_[result,gain,locked,gain-locked,switch,pred,gain < -EPS,versions,count]

def evaluate(prior,r,audit):
    from alchemy_public_ties import observe
    view,hist,start=observe(prior,r)
    moves,w,views,pos=prior.condition(hist,r['pots'][0],start)
    codes,obj=objectives(prior.pay,moves,w,views,pos,r['pots'][1],audit)
    ok=NO_ABA[np.searchsorted(CODES,codes)]
    codes=codes[ok]
    scores=first_scores(codes,obj[:,ok])
    mask=first_choices(scores)
    idx=np.flatnonzero((views==view).all(1)&(moves==r['moves']).all((1,2)))
    assert len(idx)==1 and np.array_equal(pos[idx[0]],r['stones'][1])
    actual=np.full((2,19),-1.)
    for a in np.flatnonzero(mask.any(0)):
        tails=codes[codes//361==a]%361
        actual[:,a]=continuation(prior.pay,moves,w,views,pos,idx[0],a,tails)
    metrics=summarize(scores,mask,actual,len(w),len(codes))
    return dict(history=hist,start=start,scores=scores,mask=mask,actual=actual,
                verified=audit,versions=len(w),sequences=len(codes),metrics=metrics,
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
        for row,parts in zip(x,zip(*(data[key] for key in ('scores','mask','actual','versions','sequences')))):
            np.testing.assert_allclose(summarize(*parts),row,atol=1e-11,rtol=0)
        return (sp,j),x

def aggregate(rows):
    t={}
    for k,sp in enumerate(SPLITS):
        x=np.concatenate([rows[sp,j] for j in range(N//BATCH)])
        ids=np.random.default_rng(BS+k).integers(N,size=(10000,N),dtype=np.int32)
        t[sp]={}
        for name,col in zip(KEYS,x.T):
            lo,hi=np.quantile(col[ids].mean(1),[.025,.975])
            t[sp][name]=dict(mean=float(col.mean()),lo=float(lo),hi=float(hi))
    return t

def decide(t):
    o=t['OOD']['gain']
    if t['OOD']['switch']['mean']*N<20:call='on hold'
    elif o['hi']<.05:call='practical size below threshold'
    elif o['mean']>=.05 and min(o['lo'],t['ID']['gain']['mean'])>0:call='supported'
    else:call='on hold'
    return 'first-choice value of keeping three times under public-reaction replanning '+call

def publish(rows):
    t=aggregate(rows)
    write(D/'statistics.json',**t)
    dec=decide(t)
    rules=PLAN.read_text().split('## Conditions')[1].split('## Verdict')[0].strip()
    lines=['# E373 · Public-reaction replanning and the first choice in Alchemy · offline diagnostic','',dec,'',rules,'',
           '10,000 paired resamples of 8,192 per split. [All draws](E373/cells.md). Restricted scores per method; gain is Joint−Pair, locked_gain is JointLocked−PairLocked, interaction is gain−locked_gain, pred is the difference predicted beforehand, switch is the replacement rate, loss is the fraction with a score drop, versions is the number of remaining hypotheses, sequences is the number of candidate sequences.','',
           PLAN.read_text().split('## Verdict')[1].strip().split('\n\n')[0],'',
           '|Split|Metric|Mean|95% interval|','|---|---|---:|---|']
    for sp in SPLITS:
        for k,v in t[sp].items():
            lines.append(f"|{sp}|[heuristic] {k}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|")
    cells=['# E373 · Per-draw values','',rules,'','|Split|Generation seed|'+'|'.join('[heuristic] '+k for k in KEYS)+'|','|---|---|'+'---:|'*len(KEYS)]
    for sp,j in JOBS:
        for i,row in enumerate(rows[sp,j]):
            s=SEEDS[SPLITS.index(sp)]+BATCH*j+i
            cells.append(f'|{sp}|{s}|'+''.join(f'{x:.6f}|' for x in row))
    (D/'cells.md').write_text('\n'.join(cells)+'\n')
    jobs=[]
    for m in METH:
        vals={sp+'/value':t[sp][m]['mean'] for sp in SPLITS}
        if m=='Joint':
            vals.update({sp+'/'+k:v['mean'] for sp in SPLITS for k,v in t[sp].items() if k not in METH})
        md,series=package('E373','Alchemy replan','Pair',m,373,[vals],eval_seed=list(SEEDS),K=10,H=20,
            history='first inventory probes retained for second query',trials_per_split=N,rules=rules,bootstrap_seed=BS,attempts=1)
        md['config'].update(comparison_suite='alchemy_replan',comparison_variable='first_transition_dependence')
        jobs.append((md,series))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E373',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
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
    assert set((ROOT/'raw').glob('E373-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:
        traceback.print_exc()
        log('W&B sync error. The verification report is published and only the missing records are recovered.')
    guard(True)
    from finalize import finalize
    finalize('E373','E373')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E373-*.npz'))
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
