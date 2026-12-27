"""E360. Two-pour decision diagnostic conditioned only on public responses."""
import fcntl, itertools, json, os, subprocess, sys, time, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from fixed_trial import REPO, ROOT, P, read, digest, write, raw, out, paused, SPLITS
from shape_publish import report, package
from alchemy_feedback import Family
from official_bank import native, tables, al

D=out(360)
PLAN=REPO/'research/protocols/20261222_alchemy_public_ties.md'
N,BATCH=1024,32
SEEDS=(2040510000,2040520000)
BS=2040540000
METH=('Uniform','Gini','Plan','Free')
KEYS=(*METH,'Plan_Uniform','Plan_Gini','Free_Plan','tv_U','tv_G','changed_U','changed_G','tied','versions','pred_U','pred_G')
JOBS=list(itertools.product(SPLITS,range(N//BATCH)))
def dst(sp,i):return raw(360,i,'PublicTies',sp)
def log(msg):
    line=time.strftime('%F %T KST | E360 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)

def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),P/'alchemy_feedback.py',P/'official_bank.py',P/'fixed_trial.py',
           P/'shape_publish.py',v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    return dict(experiment_id='E360',baseline='Uniform',comparison_suite='alchemy_public_ties',
        comparison_variable='public_tie_resolution',methods=METH,seeds=[360],eval_seed=SEEDS,
        bootstrap_seed=BS,K=10,H=20,groups=N,trials_per_split=N,retained_history=True,
        attempt=1,protocol=digest(PLAN),training_budget='CPU 0 updates',
        tags=['E360','alchemy-public-ties','icrl-comparison'],primary='OOD Plan minus Uniform and Gini',
        threshold=.05,expected=len(JOBS),trigger='64 checked arrays, 2048 new draws',
        evaluation_protocol='offline two pours in second inventory given first inventory probes',
        template='paired intervals, cells, links',sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(360):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)

class Prior:
    def __init__(self):
        f=Family()
        self.moves=f.moves
        self.pay=f.pay.clip(min=0)
        self.mass=np.rint(f.weight*9216).astype(np.int64)
        np.testing.assert_allclose(self.mass/9216,f.weight,rtol=0,atol=1e-14)
        self.tokens=sorted(x for x in f.inverse if x is not None)
        self.inv=np.stack([f.inverse[x] for x in self.tokens])
        self.view=np.full((32,8),-1,int)
        obs,rot=np.where(self.inv>=0)
        self.view[rot,self.inv[obs,rot]]=obs
        assert self.view.min()>=0

    def condition(self,history,colours,start):
        # Decode the public timeline under each possible perception. Filter all
        # compatible graph + potion hypotheses using only consumed colours.
        decoded=self.inv[np.r_[history,start]].T
        rows=[]
        for rot in np.flatnonzero((decoded>=0).all(1)):
            nodes=decoded[rot]
            idx=np.arange(len(self.moves))
            for t,c in enumerate(colours):
                idx=idx[self.moves[idx,nodes[t],c]==nodes[t+3]]
                if not len(idx):break
            if len(idx):
                rows.append(np.column_stack([np.full(len(idx),rot),idx]))
        assert rows
        rot,idx=np.concatenate(rows).T
        return self.moves[idx],self.mass[idx],self.view[rot],decoded[rot,-3:]

def observe(prior,r):
    view=np.array([prior.tokens.index(tuple(np.rint(x[:4]*[1,1,1,3]).astype(int))) for x in r['obs'][:8]])
    # The last three observations always contain the next three probe inputs.
    hist=list(view[r['stones'][0]])
    pos=r['stones'][0].copy()
    for t,c in enumerate(r['pots'][0]):
        slot=t%3
        pos[slot]=r['moves'][pos[slot],c]
        hist.append(view[pos[slot]])
    return view,np.array(hist),view[r['stones'][1]]

def lookup(pay,moves,pos,counts):
    # Rows are worlds. Column 0 submits directly, the rest are slot x colour.
    n=len(pos)
    base=pay[pos].sum(1)
    value=np.full((n,19),-1,np.int64)
    value[:,0]=base
    nxt=moves[np.arange(n)[:,None],pos,:]
    gain=pay[nxt]-pay[pos][:,:,None]
    value[:,1:]=np.where(counts>0,base[:,None,None]+gain,-1).reshape(n,18)
    return value

def branch_stats(w,signals,terminal):
    _,labels=np.unique(signals,return_inverse=True)
    sums=np.zeros((labels.max()+1,19),np.int64)
    np.add.at(sums,labels,w[:,None]*terminal)
    mass=np.bincount(labels,weights=w).astype(np.int64)
    winner=sums==sums.max(1,keepdims=True)
    return (w@terminal.max(1),mass@mass,sums.max(1).sum()),winner[labels]

def audit_branch(pay,moves,w,view,pos,counts,a):
    # Construct each second action by explicitly applying it and submitting
    # all stones. Group by sorted public response independently.
    n=len(w)
    after=pos.copy()
    left=counts.copy()
    if a:
        slot,c=divmod(a-1,6)
        after[:,slot]=moves[np.arange(n),after[:,slot],c]
        left[c]-=1
        signal=view[np.arange(n),after[:,slot]]
    else:
        signal=np.zeros(n,int)
        left[:]=0
    options={0:pay[after].sum(1)}
    for j,c in itertools.product(range(3),np.flatnonzero(left)):
        z=after.copy()
        z[:,j]=moves[np.arange(n),z[:,j],c]
        options[1+j*6+c]=pay[z].sum(1)
    vals=np.stack(list(options.values()),axis=1)
    q=sum(map(int,w*vals.max(1)))
    g=b=0
    mask=np.zeros((n,19),bool)
    for s in set(signal.tolist()):
        at=np.where(signal==s)[0]
        sums=w[at]@vals[at]
        b+=int(max(sums))
        g+=int(w[at].sum())**2
        mask[np.ix_(at,np.array(list(options))[sums==max(sums)])]=True
    return (q,g,b),mask

def plan(pay,moves,w,view,pos,pots):
    n=len(w)
    counts=np.bincount(pots,minlength=6)
    stats=np.full((19,3),-1,np.int64)
    second={}
    observed=view[np.arange(n)[:,None],pos]
    assert (observed==observed[0]).all()
    for a in range(19):
        after=pos.copy()
        left=counts.copy()
        if a:
            j,c=divmod(a-1,6)
            if not left[c] or observed[0,j] in observed[0,:j]:continue
            after[:,j]=moves[np.arange(n),pos[:,j],c]
            if np.array_equal(after,pos):continue
            left[c]-=1
            signal=view[np.arange(n),after[:,j]]
        else:
            left[:]=0
            signal=np.zeros(n,int)
        val=lookup(pay,moves,after,left)
        scores,win=branch_stats(w,signal,val)
        check,other=audit_branch(pay,moves,w,view,pos,counts,a)
        assert scores==check and np.array_equal(win,other)
        stats[a]=scores
        second[a]=win
    q,g,b=stats.T
    u=q==q.max()
    masks=np.stack([u,u&(g==g[u].min()),u&(b==b[u].max()),b==b.max()])
    assert (q>=b).all()
    prob=masks/masks.sum(1,keepdims=True)
    return stats,prob,second

def evaluate(prior,r):
    view,hist,start=observe(prior,r)
    moves,w,views,pos=prior.condition(hist,r['pots'][0],start)
    stats,prob,second=plan(prior.pay,moves,w,views,pos,r['pots'][1])
    # Scoring only. The true row must occur once and cannot affect the plan.
    match=np.flatnonzero((views==view).all(1)&(moves==r['moves']).all((1,2)))
    assert len(match)==1 and np.array_equal(pos[match[0]],r['stones'][1])
    assert np.array_equal(prior.pay,r['pay'].clip(min=0))
    realized=np.zeros(19)
    response=np.zeros((19,19),bool)
    for a,win in second.items():
        response[a]=win[match[0]]
        values=[]
        for b in np.flatnonzero(response[a]):
            x=r['stones'][1].copy()
            left=list(r['pots'][1])
            for choice in (a,b):
                if choice:
                    j,c=divmod(choice-1,6)
                    left.remove(c)
                    x[j]=r['moves'][x[j],c]
            values.append(r['pay'][x].clip(min=0).sum())
        realized[a]=np.mean(values)
    u,g,b,f=prob@realized
    tv=np.abs(prob[:2]-prob[2]).sum(1)/2
    forecast=prob@stats[:,2]/w.sum()
    metrics=np.r_[u,g,b,f,b-u,b-g,f-b,tv,tv>0,(prob[0]>0).sum()>1,len(w),forecast[2]-forecast[:2]]
    assert metrics.shape==(len(KEYS),) and np.isfinite(metrics).all()
    return dict(history=hist,start=start,stats=stats,prob=prob,second=response,actual=realized,
                mass=w.sum(),metrics=metrics,**{k:r[k][:2] if k in ('stones','pots') else r[k] for k in r})

def setup():
    global prior
    prior=Prior()
    # Cache deterministic graph construction only. Each trial gets a fresh RNG.
    cs=al.possible_constraints()
    graph=al.graph_distr
    dist=graph(cs)
    al.possible_constraints=lambda:cs
    al.graph_distr=lambda x:dist if x is cs else graph(x)

def batch(sp,j):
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
              **{name:np.stack([row[name] for row in rows]) for name in rows[0]})
    with np.load(path) as data:
        assert np.array_equal(data['source'],seeds) and data['protocol']==digest(PLAN) and data['split']==sp
        x=data['metrics']
        assert x.shape==(BATCH,len(KEYS))
        np.testing.assert_allclose((data['prob']@data['actual'][:,:,None])[:,:,0],x[:,:4],rtol=0,atol=1e-12)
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
    o=t['OOD']
    pairs=('Plan_Uniform','Plan_Gini')
    if min(o[key]['mean']*N for key in ('changed_U','changed_G'))<20:
        return 'public-reaction tie-breaking on hold · too few samples with different action distributions'
    if any(o[key]['hi']<.05 for key in pairs):return 'public-reaction tie-breaking practical size below threshold'
    if all(o[key]['mean']>=.05 and min(o[key]['lo'],t['ID'][key]['mean'])>0 for key in pairs):
        return 'public-reaction tie-breaking supported'
    return 'public-reaction tie-breaking on hold'

def publish(rows):
    t=aggregate(rows)
    write(D/'statistics.json',**t)
    dec=decide(t)
    rules=PLAN.read_text().split('## Conditions')[1].split('## Verdict')[0].strip()
    lines=['# E360 · Alchemy public-reaction tie-breaking · offline diagnostic','',dec,'',rules,'',
           '10,000 paired resamples of 1,024 per split. [All inventories](E360/cells.md). A method name is the restricted score; two method names give the first minus the second. tv is the first-action total variation distance, changed is the fraction where the distribution changed, pred is the score difference predicted before selection. U and G refer to Plan versus Uniform and Gini respectively. tied is the fraction of joint first place, versions is the number of remaining hypotheses. On OOD, when each contrast has at least 20 changes, it is supported if both mean differences are at least 0.05 points and both lower bounds and the ID means are all positive. If either upper bound is under 0.05 it is below threshold. Otherwise it is on hold.','',
           '|Split|Metric|Mean|95% interval|','|---|---|---:|---|']
    for sp in SPLITS:
        for k,v in t[sp].items():
            lines.append(f"|{sp}|{k}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|")
    cells=['# E360 · Per-draw values','',rules,'','|Split|Generation seed|'+'|'.join(KEYS)+'|','|---|---|'+'---:|'*len(KEYS)]
    for sp,j in JOBS:
        for i,row in enumerate(rows[sp,j]):
            s=SEEDS[SPLITS.index(sp)]+BATCH*j+i
            cells.append(f'|{sp}|{s}|'+''.join(f'{x:.6f}|' for x in row))
    (D/'cells.md').write_text('\n'.join(cells)+'\n')
    jobs=[]
    for m in METH:
        vals={sp+'/value':t[sp][m]['mean'] for sp in SPLITS}
        if m=='Plan':
            vals.update({sp+'/'+k:v['mean'] for sp in SPLITS for k,v in t[sp].items() if k not in METH})
        md,series=package('E360','Alchemy public ties','Uniform',m,360,[vals],eval_seed=list(SEEDS),K=10,H=20,
            history='first inventory probes retained for second query',trials_per_split=N,rules=rules,bootstrap_seed=BS,attempts=1)
        md['config'].update(comparison_suite='alchemy_public_ties',comparison_variable='public_tie_resolution')
        jobs.append((md,series))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E360',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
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
    assert set((ROOT/'raw').glob('E360-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E360','E360')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E360-*.npz'))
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
