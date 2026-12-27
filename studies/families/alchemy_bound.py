"""E296: conservative value of public memory, offline bounds only."""
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from shape_publish import report,package
from alchemy_feedback import Family,build
import numpy as np
import itertools,time,json,os,sys,fcntl,subprocess,traceback
from pathlib import Path
D=out(296)
PLAN=REPO/'research/protocols/20261222_alchemy_bound.md'
N,G=16,32
METH=('B','U1','U2','F')
KEYS=(*METH,'lower_gap','forgetting_floor','reconstruction_gap','remaining','support')
SEEDS=(2026160296,2026260296)
BS=2026460296
JOBS=list(itertools.product(SPLITS,range(G)))
def dst(sp,i):return raw(296,i,'Bound',sp)
def log(msg):
    line=time.strftime('%F %T KST | E296 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def past():
    return [out(177)/'train.npz']+[out(i)/(sp+'.npz') for i in (177,209,243,294,295) for sp in SPLITS]
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),*past(),P/'official_teacher.cpp',P/'feedback_values.cpp',
           P/'fixed_trial.py',P/'shape_publish.py',P/'alchemy_feedback.py',P/'official_bank.py',
           v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    return dict(experiment_id='E296',baseline='U2',comparison_suite='alchemy_bound',
       comparison_variable='history_information',methods=METH,seeds=[296],eval_seed=SEEDS,
       permutation_seed=2026360296,bootstrap_seed=BS,K=10,H=20,groups=G,trials_per_split=N*G,
       retained_history='B 180 public transitions, U1 U2 no prefix',attempt=1,protocol=digest(PLAN),
       training_budget='no model, CPU 0 updates',tags=['E296','alchemy_bound','icrl-comparison'],
       primary='OOD B minus U2',threshold=.5,expected=len(JOBS),trigger='64 verified groups',
       evaluation_protocol='offline tenth inventory bounds, 16 worlds each',template='paired group intervals, links',
       sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(296):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)
def perms():
    for a in itertools.permutations(range(3)):
        for flip in itertools.product(range(2),repeat=3):
            yield (2*np.array(a)[:,None]+(np.arange(2)^np.array(flip)[:,None])).ravel()
def codes(r):
    maps=np.stack(list(perms()))
    moves=r['moves'][:,maps].transpose(1,0,2)
    z=np.tile(r['world'],(48,1))
    z[:,:9]=(r['world'][:9].reshape(3,3)[maps[:,::2]//2]*(1-2*(maps[:,::2]%2))[:,:,None]).reshape(48,9)
    z[:,21:]=(moves!=np.arange(8)[None,:,None]).reshape(48,48)
    assert len(set(map(tuple,z)))==48
    np.testing.assert_array_equal(z[0],r['world'])
    return z,moves
def groups():
    from official_bank import native,tables,al
    cs=al.possible_constraints()
    graph=al.graph_distr
    weights=graph(cs)
    al.possible_constraints=lambda:cs
    al.graph_distr=lambda x:weights if x is cs else graph(x)
    used=set()
    for f in past():
        with np.load(f) as a:used.update(map(tuple,a['world']))
    for sp in ('OOD','ID'):
        idx=SPLITS.index(sp)
        level='rotation_and_'+('bottleneck3' if idx else 'random_bottleneck')
        seen=set()
        for seed in range(SEEDS[idx],SEEDS[idx]+5000):
            guard()
            r=tables(native(level,seed))
            signature=tuple(r['obs'].ravel())
            if signature in seen:continue
            z,m=codes(r)
            free=[i for i,x in enumerate(z) if tuple(x) not in used]
            if len(free)<N:continue
            i=len(seen)
            take=np.random.default_rng(2026360296+100*idx+i).choice(free,N,replace=False)
            used.update(map(tuple,z[take]))
            seen.add(signature)
            yield sp,i,dict(r,source=seed,world=z[take],moves=m[take],selected=take)
            if len(seen)==G:break
        assert len(seen)==G,'insufficient disjoint groups'
def records(w):
    row=np.arange(N)
    before=np.empty((N,9,12),int)
    after=before.copy()
    for t in range(9):
        x=np.tile(w['stones'][t],(N,1))
        for j,c in enumerate(w['pots'][t]):
            node=x[:,j%3].copy()
            before[:,t,j]=node
            x[:,j%3]=w['moves'][row,node,c]
            after[:,t,j]=x[:,j%3]
    obs=np.rint(w['obs'][:8,:4]*[1,1,1,3]).astype(int)
    return obs[before],obs[after],obs[w['stones'][9]]
def certified(fam,pre,post,pots,current):
    # Only public tuples are arguments. Choose a canonical labelling of
    # the first compatible map. Uncertain edges are never taken.
    def ids(x):
        return np.stack([fam.inverse[tuple(a)] for a in x.reshape(-1,4)]).T
    u,v,c=ids(pre),ids(post),ids(current)
    maps=np.where((np.column_stack([u,v,c])>=0).all(1))[0]
    mi=[];gi=[]
    for k in maps:
        ok=np.arange(len(fam.moves))
        for a,b,col in zip(u[k],v[k],pots.ravel()):
            ok=ok[fam.moves[ok,a,col]==b]
            if not len(ok):break
        if len(ok):
            mi.extend([k]*len(ok));gi.extend(ok)
    assert len(mi)
    first=mi[0]
    names=[None]*8
    for x,t in fam.inverse.items():
        if x is not None and t[first]>=0:names[t[first]]=x
    # Translate from first coordinates into each survivor, and back.
    translate=np.stack([fam.inverse[x][mi] for x in names],axis=1)
    result=np.repeat(np.arange(8)[:,None],6,1)
    for a in range(8):
        if (translate[:,a]<0).any():continue
        dest=fam.moves[gi,translate[:,a],:]
        for col,b in enumerate(dest[0]):
            if np.array_equal(dest[:,col],translate[:,b]):result[a,col]=b
    return result,c[first],np.array(names),np.stack([mi,gi],1)
def solve(fn,moves,pay,pots,states,times):
    n=len(states)
    arr=[np.ascontiguousarray(a,np.int32) for a in (moves,np.arange(n),pay,pots,states,times)]
    assert [a.shape for a in arr]==[(n,8,6),(n,),(8,),(n,12),(n,3),(n,)]
    for i,lim in [(0,8),(3,7),(4,8)]:assert arr[i].min()>=0 and arr[i].max()<lim
    q=np.full((n,40),-100,np.int32)
    fn(n,*[a.ctypes.data for a in arr],q.ctypes.data)
    return q
def bounds(w,fn,fam):
    pre,post,cur=records(w)
    tables=[];states=[];counts=[];names=[]
    truth=np.rint(w['obs'][:8,:4]*[1,1,1,3]).astype(int)
    assert np.array_equal(fam.pay,w['pay'])
    obs_id=fam.maps[tuple(map(tuple,truth))]
    for j in range(N):
        mv,x,view,ids=certified(fam,pre[j],post[j],w['pots'][:9],cur)
        actual=fam.idx[w['moves'][j].astype(np.int32).tobytes()]
        assert ((ids==[obs_id,actual]).all(1)).any()
        np.testing.assert_array_equal(view[x],cur)
        for a,col in zip(*np.where(mv!=np.arange(8)[:,None])):
            u=np.flatnonzero((truth==view[a]).all(1)).item()
            np.testing.assert_array_equal(truth[w['moves'][j,u,col]],view[mv[a,col]])
        tables.append(mv);states.append(x);names.append(view);counts.append(len(ids))
    pots=np.tile(w['pots'][9],(N,1))
    qB=solve(fn,tables,fam.pay,pots,np.array(states),np.zeros(N))
    x=np.tile(w['stones'][9],(N,1))
    q=solve(fn,w['moves'],fam.pay,pots,x,np.zeros(N))
    # Option 0 stops potion use. Other options select a stone and a slot.
    h,j=np.indices((3,12)).reshape(2,-1)
    y=np.repeat(x[:,None,:],36,axis=1)
    signal=w['moves'][np.arange(N)[:,None],x[:,h],pots[:,j]]
    y[:,np.arange(36),h]=signal
    left=np.repeat(pots[:,None,:],36,axis=1)
    left[:,np.arange(36),j]=6
    q2=solve(fn,np.repeat(w['moves'],36,axis=0),fam.pay,left.reshape(-1,12),
             y.reshape(-1,3),np.ones(N*36)).reshape(N,36,40)
    u1=q[:,2+13*h+j]
    np.testing.assert_array_equal(u1,q2[:,:,0])
    assert (q2<=u1[:,:,None]).all()
    stop=np.maximum(0,fam.pay[x]).sum(1)
    second=np.concatenate([np.maximum(0,fam.pay[y]).sum(2)[:,:,None],q2[:,:,2+13*h+j]],axis=-1)
    # Group by public reaction. Mapping from node to public tuple is fixed, injective.
    u2=[];rem=[]
    for a in range(36):
        score=sz=0
        for sig in np.unique(signal[:,a]):
            use=signal[:,a]==sig
            score+=second[use,a,:].sum(0).max()
            sz+=int(use.sum())**2
        u2.append(score/N);rem.append(sz/N)
    high=q[:,0].mean()
    h1=max(stop.mean(),u1.mean(0).max())
    h2=max(stop.mean(),max(u2))
    low=qB[:,0].mean()
    assert high>=h1>=h2>=stop.mean() and (qB[:,0]<=q[:,0]).all() and (qB[:,0]>=stop).all()
    return dict(pre=pre,post=post,current=cur,states=states,certified=tables,views=names,
        counts=counts,qB=qB,q=q,q2=q2,signal=signal,u2=u2,remaining=rem,
        metrics=np.array([low,h1,h2,high,low-h2,high-h2,high-low,min(rem),np.mean(counts)]))
def aggregate(rows):
    idx=np.random.default_rng(BS).integers(G,size=(10000,G))
    result={}
    for sp in SPLITS:
        a=np.stack([rows[sp,i] for i in range(G)])
        outstats={}
        for key,x in zip(KEYS,a.T):
            lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5])
            outstats[key]=dict(mean=x.mean(),lo=lo,hi=hi)
        result[sp]=outstats
    return result
def decide(t):
    a=t['OOD']['lower_gap']
    if min(t[sp]['remaining']['mean'] for sp in SPLITS)<=1:return 'on hold · distinguishable in one step'
    if a['lo']>0 and a['mean']>=.5 and t['ID']['lower_gap']['mean']>0:
        return 'information-value candidate · review transfer to learned histories'
    if a['hi']<.5:return 'below threshold · failed to demonstrate a practical size'
    return 'on hold · lower bound uncertain'
def publish(rows):
    t=aggregate(rows)
    write(D/'statistics.json',**t)
    dec=decide(t)
    rules=PLAN.read_text().split('## Independent data and information')[1].split('## Pre-registered verdict')[0].strip()
    lines=['# E296 · Lower bound on the value of public Alchemy history · offline diagnostic','',dec,'',
           'Only the registered bound computation was run. No training or policy rollouts. Paired 95% intervals per group, 10,000 resamples. [Full per-group table](E296/cells.md)','',
           rules,'','|Split|Metric|Mean|95% interval|','|---|---|---:|---|']
    for sp in SPLITS:
        for k,v in t[sp].items():
            lines.append(f"|{sp}|{k}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|")
    long=['# E296 · Per-group values','',rules,'','|Split|Group|Generation seed|'+'|'.join(KEYS)+'|','|---|---|---|'+'---:|'*len(KEYS)]
    for sp,i in JOBS:
        with np.load(dst(sp,i)) as f:seed=int(f['source'])
        long.append(f'|{sp}|{i}|{seed}|'+''.join(f'{x:.6f}|' for x in rows[sp,i]))
    (D/'cells.md').write_text('\n'.join(long)+'\n')
    jobs=[]
    for m in METH:
        row={}
        for sp in SPLITS:
            row[sp+'/value']=t[sp][m]['mean']
            if m=='B':row.update({sp+'/'+k:t[sp][k]['mean'] for k in KEYS[4:]})
        md,vals=package('E296','Alchemy bound','U2',m,296,[row],eval_seed=list(SEEDS),K=10,H=20,
            history='B first 180 events, U1 U2 reset, F oracle',trials_per_split=G*N,rules=rules)
        md['config'].update(comparison_suite='alchemy_bound',comparison_variable='history_information')
        jobs.append((md,vals))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E296',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
    log(dec)
def pipeline():
    guard(True)
    fam=Family()
    fn=build()
    rows={}
    for sp,i,w in groups():
        guard()
        target=dst(sp,i)
        sig=dict(**w,protocol=digest(PLAN),split=sp,index=i)
        if not target.exists():
            r=bounds(w,fn,fam)
            write(target,**sig,**r)
        with np.load(target) as f:
            for k,a in sig.items():np.testing.assert_array_equal(f[k],a)
            val=f['metrics']
            assert val.shape==(len(KEYS),) and np.isfinite(val).all()
            assert val[0]==f['qB'][:,0].mean() and val[3]==f['q'][:,0].mean()
            assert val[4]==val[0]-val[2] and val[4]==val[5]-val[6]
            rows[sp,i]=val
        if (i+1)%4==0:log(f'{sp} {i+1}/{G} groups checked')
    guard(True)
    assert set((ROOT/'raw').glob('E296-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E296','E296')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E296-*.npz'))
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
