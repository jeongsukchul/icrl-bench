"""E372. Marginal versus persistent transition rules, with identical public evidence."""
import fcntl, itertools, json, os, subprocess, sys, time, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from fixed_trial import REPO, ROOT, P, read, digest, write, raw, out, paused, SPLITS
from shape_publish import report, package

D=out(372)
PLAN=REPO/'research/protocols/20261223_alchemy_persistence.md'
N,BATCH=4096,32
SEEDS=(2040810000,2040820000)
BS=2040840000
METH=('Step','JointStep','Pair','JointPair')
KEYS=(*METH,'step_gain','pair_gain','step_switch','pair_switch','step_pred','pair_pred',
      'step_loss','pair_loss','versions','sequences')
JOBS=list(itertools.product(SPLITS,range(N//BATCH)))
def dst(sp,i):return raw(372,i,'Persistence',sp)
def log(msg):
    line=time.strftime('%F %T KST | E372 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)

def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,P/'alchemy_mass.py',Path(__file__),P/'alchemy_public_ties.py',P/'alchemy_feedback.py',
           P/'official_bank.py',P/'fixed_trial.py',P/'shape_publish.py',
           v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    return dict(experiment_id='E372',baseline='Step',comparison_suite='alchemy_persistence',
        comparison_variable='transition_dependence',methods=METH,seeds=[372],eval_seed=SEEDS,
        bootstrap_seed=BS,K=10,H=20,groups=N,trials_per_split=N,retained_history=True,
        attempt=1,protocol=digest(PLAN),training_budget='CPU 0 updates',
        tags=['E372','alchemy-persistence','icrl-comparison'],primary="OOD JointStep minus Step, then JointPair minus Pair",
        threshold=.05,min_switches=20,expected=len(JOBS),trigger='256 checked arrays, 8192 new draws',
        evaluation_protocol='offline fixed sequences in second inventory given first inventory probes',
        template='paired intervals, cells, links',sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(372):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)

from alchemy_mass import allowed,simulate,TRIPLES,CODES
EPS=1e-9
# Compact each stone's action subsequence. Zero denotes an identity transition.
LOCAL=np.stack([np.where((TRIPLES-1)//6==s,(TRIPLES-1)%6+1,0) for s in range(3)],1)
LOCAL=np.take_along_axis(LOCAL,np.argsort(LOCAL==0,axis=2,kind='stable'),axis=2)
KEEP=~((LOCAL[:,:,1:]==LOCAL[:,:,:-1])&(LOCAL[:,:,1:]>0)).any((1,2))

def objectives(pay,moves,w,views,pos,pots,audit):
    valid=allowed(moves,views,pos,pots)&KEEP
    a,b,c=LOCAL[valid].transpose(2,1,0)
    total=np.zeros((3,a.shape[1]))
    for view in np.unique(views,axis=0):
        ix=(views==view).all(1)
        assert np.all(pos[ix]==pos[ix][0])
        mass=w[ix].sum()
        prob=w[ix]/mass
        n=len(prob)
        m=np.concatenate([np.broadcast_to(np.arange(8)[None,:,None],(n,8,1)),moves[ix]],2)
        t=np.einsum('i,ixay->xay',prob,np.eye(8)[m])
        last=t@pay
        step=np.einsum('xay,ybz,zc->xabc',t,t,last,optimize=True)
        row=np.arange(n)[:,None,None,None]
        y=m[row,m[:,:,:,None],np.arange(7)]
        pair=np.einsum('i,ixabc->xabc',prob,last[y])
        joint=np.einsum('i,ixabc->xabc',prob,pay[m[row[...,None],y[...,None],np.arange(7)]])
        total+=mass*np.stack([v[pos[ix][0,:,None],a,b,c].sum(0) for v in (step,pair,joint)])
    total/=w.sum()
    np.testing.assert_allclose(total[0,~b.any(0)],total[2,~b.any(0)],rtol=0,atol=EPS)
    np.testing.assert_allclose(total[1,~c.any(0)],total[2,~c.any(0)],rtol=0,atol=EPS)
    if audit:
        actions=TRIPLES[valid]
        for i in range(0,len(actions),128):
            x=simulate(moves,views,pos,actions[i:i+128])
            np.testing.assert_allclose(w@pay[x].sum(2)/w.sum(),total[2,i:i+128],atol=EPS,rtol=0)
    return CODES[valid],total

def select(obj):
    value=obj[2]
    free=value>=value.max()-EPS
    rows=[]
    for base in obj[:2]:
        eligible=base>=base.max()-EPS
        best=eligible&(value>=value[eligible].max()-EPS)
        rows.extend([best,best if (best&free).any() else free])
    return np.stack(rows)

def summarize(opt,actual,joint,n,count):
    assert (opt.sum(1)>0).all() and (actual>=0).all() and (actual<=45).all()
    w=opt/opt.sum(1,keepdims=True)
    v=w@actual
    diff=v[1::2]-v[::2]
    change=(opt[1::2]!=opt[::2]).any(1)
    pred=(w[1::2]-w[::2])@joint
    assert (pred[change]>0).all() and (diff[~change]==0).all()
    return np.r_[v,diff,change,pred,diff < -EPS,n,count]

def evaluate(prior,r,audit):
    from alchemy_public_ties import observe
    view,hist,start=observe(prior,r)
    moves,w,views,pos=prior.condition(hist,r['pots'][0],start)
    codes,obj=objectives(prior.pay,moves,w,views,pos,r['pots'][1],audit)
    opt=select(obj)
    keep=opt.any(0)
    codes,chosen,values=codes[keep],opt[:,keep],obj[:,keep]
    idx=np.flatnonzero((views==view).all(1)&(moves==r['moves']).all((1,2)))
    assert len(idx)==1 and np.array_equal(pos[idx[0]],r['stones'][1])
    actions=np.stack(np.unravel_index(codes,(19,)*3),1)
    x=simulate(moves[idx],views[idx],pos[idx],actions)
    actual=prior.pay[x[0]].sum(1)
    metrics=summarize(chosen,actual,values[2],len(w),len(keep))
    return dict(history=hist,start=start,codes=codes,opt=chosen.T,actual=actual,values=values.T,
                verified=audit,versions=len(w),sequences=len(keep),metrics=metrics,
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
        offsets=np.cumsum([0]+[len(x['codes']) for x in rows])
        ragged=('codes','opt','actual','values')
        write(path,offsets=offsets,source=seeds,protocol=digest(PLAN),split=sp,
              **{key:(np.concatenate if key in ragged else np.stack)([a[key] for a in rows]) for key in rows[0]})
    with np.load(path) as data:
        assert np.array_equal(data['source'],seeds) and data['protocol']==digest(PLAN) and data['split']==sp
        assert np.array_equal(data['verified'],np.arange(BATCH)==0)
        x=data['metrics']
        offsets,codes,opt,hits=data['offsets'],data['codes'],data['opt'],data['values']
        assert x.shape==(BATCH,len(KEYS)) and offsets[-1]==len(codes)==len(opt)==len(hits)==len(data['actual'])
        for i in range(BATCH):
            sec=slice(offsets[i],offsets[i+1])
            np.testing.assert_allclose(summarize(opt[sec].T,data['actual'][sec],hits[sec,2],data['versions'][i],data['sequences'][i]),x[i],atol=1e-11,rtol=0)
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
    def call(prefix):
        o=t['OOD'][prefix+'_gain']
        if t['OOD'][prefix+'_switch']['mean']*N<20:return 'on hold'
        if o['hi']<.05:return 'practical size below threshold'
        if o['mean']>=.05 and min(o['lo'],t['ID'][prefix+'_gain']['mean'])>0:return 'supported'
        return 'on hold'
    first=call('step')
    second=call('pair') if first=='supported' else 'test not entered'
    return 'value of keeping the same rule versus independent transitions '+first+' · additional value versus keeping twice '+second

def publish(rows):
    t=aggregate(rows)
    write(D/'statistics.json',**t)
    dec=decide(t)
    rules=PLAN.read_text().split('## Conditions')[1].split('## Verdict')[0].strip()
    lines=['# E372 · Temporal consistency of Alchemy transition rules · offline diagnostic','',dec,'',rules,'',
           '10,000 paired resamples of 4,096 per split. [All draws](E372/cells.md). Restricted scores per method; step is JointStep−Step, pair is JointPair−Pair. gain is the actual difference, pred is the difference predicted beforehand, switch is the replacement rate, loss is the fraction with a score drop, versions is the number of remaining hypotheses, sequences is the number of candidate sequences.','',
           PLAN.read_text().split('## Verdict')[1].strip().split('\n\n')[0],'',
           '|Split|Metric|Mean|95% interval|','|---|---|---:|---|']
    for sp in SPLITS:
        for k,v in t[sp].items():
            lines.append(f"|{sp}|{k}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|")
    cells=['# E372 · Per-draw values','',rules,'','|Split|Generation seed|'+'|'.join('[heuristic] '+k for k in KEYS)+'|','|---|---|'+'---:|'*len(KEYS)]
    for sp,j in JOBS:
        for i,row in enumerate(rows[sp,j]):
            s=SEEDS[SPLITS.index(sp)]+BATCH*j+i
            cells.append(f'|{sp}|{s}|'+''.join(f'{x:.6f}|' for x in row))
    (D/'cells.md').write_text('\n'.join(cells)+'\n')
    jobs=[]
    for m in METH:
        vals={sp+'/value':t[sp][m]['mean'] for sp in SPLITS}
        if m=='JointStep':
            vals.update({sp+'/'+k:v['mean'] for sp in SPLITS for k,v in t[sp].items() if k not in METH})
        md,series=package('E372','Alchemy persistence','Step',m,372,[vals],eval_seed=list(SEEDS),K=10,H=20,
            history='first inventory probes retained for second query',trials_per_split=N,rules=rules,bootstrap_seed=BS,attempts=1)
        md['config'].update(comparison_suite='alchemy_persistence',comparison_variable='transition_dependence')
        jobs.append((md,series))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E372',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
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
    assert set((ROOT/'raw').glob('E372-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:
        traceback.print_exc()
        log('W&B sync error. The verification report is published and only the missing records are recovered.')
    guard(True)
    from finalize import finalize
    finalize('E372','E372')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E372-*.npz'))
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
