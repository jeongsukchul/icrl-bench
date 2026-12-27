"""E296: conservative value of public memory, offline bounds only."""
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from shape_publish import report,package
from alchemy_bound import codes,past as oldpast,dst as prior,JOBS as OLD
from alchemy_twins import BASE,SS,modeldir,training
import numpy as np
import itertools,time,json,os,sys,fcntl,subprocess,traceback,tempfile,ctypes as ct
from pathlib import Path
D=out(297)
PLAN=REPO/'research/protocols/20261222_alchemy_adaptive.md'
N,G,B=8,16,128
SEEDS=(2026160297,2026260297)
ES,BS=2026370297,2026460297
JOBS=list(itertools.product(SS,BASE,SPLITS))
CELLS=list(itertools.product(SPLITS,range(G)))
def dst(s,m,sp):return raw(297,s,m,sp)
def cell(sp,i):return raw(297,i,'Plan',sp)
def paths():return [dst(*a) for a in JOBS]+[cell(*a) for a in CELLS]
def past():return oldpast()+[prior(*a) for a in OLD]
def log(msg):
    line=time.strftime('%F %T KST | E297 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),*past(),P/'adaptive_inventory.cpp',training(209),P/'official_teacher.cpp',
           ROOT/'deps/teacher177.so',v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    files += [P/(k+'.py') for k in ('fixed_trial','shape_publish','official_bank','official_env','alchemy_twins',
         'alchemy_bound','prefix_model','prefix_run','parity_run')]
    for s,m in itertools.product(SS,BASE):
        f=modeldir(209,s)/(m+'.msgpack')
        info=read(f.with_suffix('.json'))
        assert digest(f)==info['sha'] and info['protocol']==digest(training(209))
        files.extend([f,f.with_suffix('.json')])
    return dict(experiment_id='E297',baseline='Reset',comparison_suite='alchemy_adaptive',
       comparison_variable='retained_information',methods=BASE,seeds=SS,eval_seed=[ES,ES+1],world_starts=SEEDS,
       permutation_seed=2026360297,bootstrap_seed=BS,K=10,H=20,groups=G,trials_per_split=B,
       retained_history=True,attempt=1,protocol=digest(PLAN),training_budget='E209 frozen CPU 0 updates',
       tags=['E297','alchemy_adaptive','icrl-comparison'],primary='OOD ASTEROID Keep minus Reset',
       threshold=.5,expected=len(paths()),trigger='42 trajectories and 32 verified adaptive tables',
       evaluation_protocol='shared group noise, 10 trials, trial 10 adaptive DP without revelation',
       template='paired values, episode curves and local runs',sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(297):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)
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
            take=np.random.default_rng(2026360297+100*idx+i).choice(free,N,replace=False)
            used.update(map(tuple,z[take]))
            seen.add(signature)
            yield sp,i,dict(r,source=seed,world=z[take],moves=m[take],selected=take)
            if len(seen)==G:break
        assert len(seen)==G,'insufficient disjoint groups'

def prepare():
    sets={sp:[] for sp in SPLITS}
    for sp,i,w in groups():sets[sp].append(w)
    for sp,rows in sets.items():
        assert len(rows)==G
        data={k:np.stack([r[k] for r in rows]) for k in rows[0]}
        path=D/(sp+'.npz')
        if path.exists():
            with np.load(path) as f:
                for k,v in data.items():np.testing.assert_array_equal(v,f[k])
        else:write(path,**data)
    return {sp:dict(np.load(D/(sp+'.npz'))) for sp in SPLITS}

def runner(m):
    import jax,jax.numpy as j
    from prefix_model import Policy,Estimator,encode
    from parity_run import Mixture
    from official_env import mask,step,query,start
    est=Mixture(69) if m=='GMM4' else Estimator(m,69) if m in BASE[3:] else None
    @jax.jit
    def run(p,w,seed):
        mem=j.zeros((B,200,32))
        def trial(mem,k):
            def body(c,t):
                state,h=c
                q=query(w,state,k,t)
                ix=20*k+t
                valid=j.broadcast_to(j.arange(200)<ix,(B,200))
                r,a=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed),ix))
                if est is None:z=j.zeros((B,0,1))
                else:
                    # vmap over the eight worlds with identical keys per group.
                    args={} if m=='GMM4' else dict(noise=jax.random.normal(r,(G,1,69)))
                    def draw(hh):
                        return est.apply(p['est'],hh,valid[::N],r,**args)
                    z=jax.vmap(draw,in_axes=1,out_axes=1)(h.reshape(G,N,200,32)).reshape(B,1,69)
                logits=Policy(40,False).apply(p['policy'],h,valid,q,z)
                noise=j.repeat(jax.random.gumbel(a,(G,40)),N,axis=0)
                act=j.argmax(j.where(mask(q),logits+noise,-1e9),axis=-1)
                nxt,reward=step(w,state,k,act)
                tr=j.concatenate([q,jax.nn.one_hot(act,40),j.full((B,1),t==19),reward[:,None]/15],1)
                return (nxt,h.at[:,ix].set(encode(p['polmem'],tr))),(act,reward)
            (_,mem),vals=jax.lax.scan(body,(start(w,k),mem),j.arange(20))
            return mem,vals
        return jax.lax.scan(trial,mem,j.arange(10))[1]
    return run

def flat(bank):
    v={k:np.repeat(bank[k],N,axis=0) for k in ('obs','pots','stones','pay')}
    v['moves']=bank['moves'].reshape(B,8,6)
    return v

def replay(r,bank,s,m,sp):
    assert (r['seed'],r['method'],r['split'],r['eval_seed'])==(s,m,sp,ES+SPLITS.index(sp))
    assert r['protocol']==digest(PLAN) and r['bank']==digest(D/(sp+'.npz'))
    np.testing.assert_array_equal(r['world'],bank['world'].reshape(B,69))
    w=flat(bank)
    a=r['action']
    assert a.shape==(B,10,20) and np.isin(a,np.arange(40)).all()
    x=w['stones'].copy()
    pots=w['pots'].copy()
    reward=np.zeros(a.shape,int)
    support=np.ones((B,N),bool)
    for t in range(20):
        i,k=np.where(a[:,:,t]>0)
        h,c=np.divmod(a[i,k,t]-1,13)
        stone=x[i,k,h]
        assert (stone<8).all()
        d=c>0
        col=pots[i[d],k[d],c[d]-1]
        assert (col>=0).all()
        nxt=w['moves'][i[d],stone[d],col]
        if t<19:
            predicted=bank['moves'][i[d]//N,:,stone[d],col]
            seen=(k[d]<9)[:,None]
            np.logical_and.at(support,i[d],(~seen)|(predicted==nxt[:,None]))
        x[i[d],k[d],h[d]]=nxt
        pots[i[d],k[d],c[d]-1]=-1
        x[i[~d],k[~d],h[~d]]=8
        reward[i[~d],k[~d],t]=w['pay'][i[~d],stone[~d]]
    np.testing.assert_array_equal(reward,r['step_reward'])
    np.testing.assert_array_equal(reward.sum(2),r['reward'])
    mask=support.reshape(G,N,N)
    assert np.diagonal(mask,axis1=1,axis2=2).all()
    g,i,j=np.where(mask)
    np.testing.assert_array_equal(mask[g,i],mask[g,j])
    np.testing.assert_array_equal(a[g*N+i,:9],a[g*N+j,:9])
    return mask.astype(int)@(1<<np.arange(N))

def build():
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        lib=tmp+'/adaptive.so'
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(P/'adaptive_inventory.cpp'),'-o',lib],check=True)
        fn=ct.CDLL(lib).adaptive
        fn.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_void_p,ct.c_void_p]
        fn.restype=None
        return fn
def evaluate(fn,b,i,masks):
    from official_env import labels
    mv,pay,x,pots=[np.ascontiguousarray(a,np.int32) for a in
        (b['moves'][i],b['pay'][i],b['stones'][i,9],b['pots'][i,9])]
    assert mv.shape==(N,8,6) and x.shape==(3,) and pots.shape==(12,) and pay.shape==(8,)
    assert 0<=mv.min()<=mv.max()<8 and 0<=x.min()<=x.max()<8 and 0<=pots.min()<=pots.max()<6
    assert len(set(map(tuple,b['obs'][i,:8])))==8
    assert masks.shape==(len(SS),len(BASE),N) and (masks>0).all() and (masks<256).all()
    codes=np.unique(np.r_[masks.ravel(),1<<np.arange(N),255]).astype(np.int32)
    values=np.zeros_like(codes)
    fn(*[a.ctypes.data for a in (mv,pay,x,pots)],len(codes),codes.ctypes.data,values.ctypes.data)
    lookup=dict(zip(codes,values))
    assert (values>=0).all()
    w=dict(moves=mv,pay=np.tile(pay,(N,1)),pots=np.tile(pots,(N,1,1)))
    states=np.ones((N,1,1,15),np.int32);states[:,:,:,:3]=x
    oracle=labels(w,states)[1].reshape(-1)
    np.testing.assert_array_equal(oracle,[lookup[1<<j] for j in range(N)])
    reset=lookup[255]/N
    keep=np.empty(masks.shape[:2])
    count=np.empty_like(keep)
    for j,m in np.ndindex(keep.shape):
        u=np.unique(masks[j,m])
        assert sum(int(t).bit_count() for t in u)==N and np.bitwise_or.reduce(u)==255
        keep[j,m]=sum(lookup[t] for t in u)/N
        count[j,m]=sum(int(t).bit_count()**2 for t in u)/N
    assert (keep>=reset).all() and (keep<=oracle.mean()).all()
    return dict(codes=codes,values=values,oracle=oracle,reset=reset,keep=keep,count=count)
def decision(st):
    a=st['OOD']['ASTEROID/gap']
    if a['mean']>=.5 and a['lo']>0 and min(a['seeds'])>0 and st['ID']['ASTEROID/gap']['mean']>0:
        return 'conditional decision-value candidate · review actual use by the trained policy'
    if a['hi']<.5:return 'below threshold · conditional value of the actual history is under the practical threshold'
    return 'on hold · conditional value interval uncertain'
def publish(traces,plans):
    idx=np.random.default_rng(BS).integers(G,size=(10000,G))
    def stat(x):
        y=x.mean(0)
        lo,hi=np.percentile(y[idx].mean(1),[2.5,97.5])
        return dict(mean=y.mean(),lo=lo,hi=hi,seeds=x.mean(1).tolist())
    t={};episodes=[];paired=[];summary=[];jobs=[]
    for sp in SPLITS:
        q=t[sp]={}
        reset=np.tile([plans[sp,i]['reset'] for i in range(G)],(3,1))
        f=np.tile([plans[sp,i]['oracle'].mean() for i in range(G)],(3,1))
        q['reset']=stat(reset);q['oracle']=stat(f);q['ceiling']=stat(f-reset)
        scores={};gap={}
        for j,m in enumerate(BASE):
            keep=np.stack([plans[sp,i]['keep'][:,j] for i in range(G)],axis=1)
            count=np.stack([plans[sp,i]['count'][:,j] for i in range(G)],axis=1)
            gap[m]=keep-reset
            y=np.stack([traces[s,m,sp] for s in SS])
            scores[m]=y.sum(-1).reshape(3,G,N).mean(-1)
            for k,z in [('gap',gap[m]),('keep',keep),('support',count),('cumulative',scores[m])]:
                q[m+'/'+k]=stat(z)
            for seed,curve in zip((*SS,'mean'),[*y.mean(1),y.mean((0,1))]):
                for h in range(10):
                    episodes.append(f'|{sp}|{m}|{seed}|{h+1}|{curve[h]:.5f}|—|—|{curve[:h+1].sum():.5f}|—|—|—|')
            a=q[m+'/gap']
            summary.append(f"|{sp}|{m}|{keep.mean():.4f}|{reset.mean():.4f}|{f.mean():.4f}|{a['mean']:.4f} [{a['lo']:.4f}, {a['hi']:.4f}]|{count.mean():.3f}|{scores[m].mean():.4f}|—|—|")
        for m,b in itertools.product(BASE,('DPT','ASTEROID','Replay','FM')):
            if b==m:continue
            for name,data in [('gap',gap),('cumulative',scores)]:
                q[m+'-'+b+'/'+name]=stat(data[m]-data[b])
        for k,v in q.items():
            paired.append(f"|{sp}|{k}|{v['mean']:.5f}|[{v['lo']:.5f}, {v['hi']:.5f}]|"+' / '.join(f'{x:.5f}' for x in v['seeds'])+'|—|—|')
    dec=decision(t)
    write(D/'statistics.json',**t)
    rules=PLAN.read_text().split('## Design')[1].split('## Verdict')[0].strip()
    desc='Cost, budget and violation rate are undefined. Intervals are 95% from 10,000 resamples of 16 groups after averaging fixed seeds. gap is Keep−Reset, ceiling is F−Reset, support is the number of remaining candidates, cumulative is the actual cumulative Return.'
    (D/'episodes.md').write_text('\n'.join(['# E297 · All episodes','',rules,'',desc,'','|Split|Policy|Seed|Episode|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|',*episodes])+'\n')
    (D/'contrasts.md').write_text('\n'.join(['# E297 · Paired differences','',rules,'',desc,'','|Split|Metric|Mean|Interval|52 / 53 / 54|Cost|Violation rate|','|---|---|---|---|---|---|---|',*paired])+'\n')
    lines=['# E297 · Conditional decision value of the actual Alchemy history','',dec,'',
        'Primary contrast: Keep−Reset on the OOD ASTEROID collection history, practical threshold +0.50. The rollout performance of the trained policy is separated from the score obtained by the last-episode planner.',
        rules,desc,'[All episodes](E297/episodes.md) · [Paired differences](E297/contrasts.md)','',
        '|Split|Collection arm|Keep|Reset|F|Difference and interval|Candidates|Actual cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|---|---|---|---|',*summary]
    for m in BASE:
        for j,s in enumerate(SS):
            curve=[dict(episode=i+1) for i in range(10)]
            for sp in SPLITS:
                y=traces[s,m,sp].mean(0)
                for i,row in enumerate(curve):
                    row[sp+'/episode']=i+1
                    row[sp+'/return']=float(y[i])
                    row[sp+'/cumulative_return']=float(y[:i+1].sum())
                for k in ('keep','reset','oracle','gap','support'):
                    curve[-1][sp+'/'+k]=t[sp][k if k in ('reset','oracle') else m+'/'+k]['seeds'][j]
            md,rr=package('E297','Alchemy adaptive','Reset',m,s,curve,eval_seed=[ES,ES+1],K=10,H=20,
                retained_history=True,trials_per_split=B,rules=rules)
            md['job_type']='eval'
            md['config'].update(comparison_suite='alchemy_adaptive',comparison_variable='retained_information',training_budget='E209 frozen')
            jobs.append((md,rr))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E297',lines,dec,paths(),lambda:jobs)
    log(dec)
def pipeline():
    guard(True)
    banks=prepare()
    import jax
    from prefix_run import load_model
    assert jax.default_backend()=='cpu'
    traces={};masks={};plans={}
    for m in BASE:
        run=runner(m)
        for s in SS:
            par=load_model(modeldir(209,s)/(m+'.msgpack'),training(209))
            for sp in SPLITS:
                guard()
                w=banks[sp]
                p=dst(s,m,sp)
                if not p.exists():
                    seed=ES+SPLITS.index(sp)
                    a,r=[np.array(x).transpose(2,0,1) for x in run(par,flat(w),seed)]
                    data=dict(action=a,step_reward=r,reward=r.sum(2),world=w['world'].reshape(B,69),
                              protocol=digest(PLAN),bank=digest(D/(sp+'.npz')),seed=s,method=m,split=sp,eval_seed=seed)
                    replay(data,w,s,m,sp)
                    write(p,**data)
                with np.load(p) as f:
                    masks[s,m,sp]=replay(f,w,s,m,sp)
                    traces[s,m,sp]=f['reward']
            log(f'{s} {m} collection verified on 2 splits')
    fn=build()
    for sp,i in CELLS:
        guard()
        matrix=np.array([[masks[s,m,sp][i] for m in BASE] for s in SS])
        path=cell(sp,i)
        if not path.exists():
            write(path,**evaluate(fn,banks[sp],i,matrix),masks=matrix,protocol=digest(PLAN),
                  split=sp,index=i,bank=digest(D/(sp+'.npz')))
        with np.load(path) as f:
            assert f['protocol']==digest(PLAN) and f['split']==sp and f['index']==i and f['bank']==digest(D/(sp+'.npz'))
            np.testing.assert_array_equal(matrix,f['masks'])
            plans[sp,i]=dict(f)
        if (i+1)%4==0:log(f'{sp} {i+1}/16 adaptive plans verified')
    guard(True)
    assert set((ROOT/'raw').glob('E297-*.npz'))==set(paths())
    if not (D/'check.json').exists():publish(traces,plans)
    else:assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths()}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E297','E297')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E297-*.npz'))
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
