"""E298. Actual policy returns under matched and mismatched history."""
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from shape_publish import report,package
from alchemy_bound import codes,past as oldpast,dst as prior,JOBS as OLD
from alchemy_twins import BASE,SS,modeldir,training
import numpy as np
import itertools,time,json,os,sys,fcntl,subprocess,traceback,tempfile,ctypes as ct
from pathlib import Path
D=out(298)
PLAN=REPO/'research/protocols/20261222_alchemy_consistency.md'
N,G,R,L=2,24,2,8
B=G*R*L*N
ARMS=('Own','Same','Wrong','Empty')
def arms(m):return ARMS+(('Z','Read') if m=='FM' else ())
SEEDS=(2026160298,2026260298)
ES,BS=2026370298,2026460298
JOBS=list(itertools.product(SS,BASE,SPLITS))
def dst(s,m,sp):return raw(298,s,m,sp)
def paths():return [dst(*a) for a in JOBS]
def past():return oldpast()+[prior(*a) for a in OLD]+[out(297)/(sp+'.npz') for sp in SPLITS]
def log(msg):
    line=time.strftime('%F %T KST | E298 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),*past(),P/'alchemy_bound.py',training(209),P/'official_teacher.cpp',
           ROOT/'deps/teacher177.so',v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    files += [P/(k+'.py') for k in ('fixed_trial','shape_publish','official_bank','official_env','alchemy_twins',
         'alchemy_bound','prefix_model','prefix_run','parity_run')]
    for s,m in itertools.product(SS,BASE):
        f=modeldir(209,s)/(m+'.msgpack')
        info=read(f.with_suffix('.json'))
        assert digest(f)==info['sha'] and info['protocol']==digest(training(209))
        files.extend([f,f.with_suffix('.json')])
    return dict(experiment_id='E298',baseline='Wrong',comparison_suite='alchemy_consistency',
       comparison_variable='prefix_rule',methods=BASE,arms={m:arms(m) for m in BASE},independent_pairs=G,prefix_repeats=R,terminal_repeats=L,seeds=SS,eval_seed=[ES,ES+1],world_starts=SEEDS,
       permutation_seed=2026360298,bootstrap_seed=BS,K=10,H=20,groups=G,trials_per_split=B,
       retained_history=True,attempt=1,protocol=digest(PLAN),training_budget='E209 frozen CPU 0 updates',
       tags=['E298','alchemy_consistency','icrl-comparison'],primary='OOD FM Same minus Wrong',
       threshold=.5,expected=len(paths()),trigger='42 verified prefix and branch archives',
       evaluation_protocol='9 trials, paired trial 10 intervention',
       template='paired values, episode curves and local runs',sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(298):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)
def prepare():
    from official_bank import native,tables,al
    cs=al.possible_constraints()
    graph=al.graph_distr
    weights=graph(cs)
    al.possible_constraints=lambda:cs
    al.graph_distr=lambda x:weights if x is cs else graph(x)
    used=set()
    for f in past():
        with np.load(f) as a:used.update(map(tuple,a['world'].reshape(-1,69)))
    banks={}
    for sp in ('OOD','ID'):
        idx=SPLITS.index(sp)
        level='rotation_and_'+('bottleneck3' if idx else 'random_bottleneck')
        rng=np.random.default_rng(2026360298+idx)
        rows=[]
        for i in rng.permutation(32):
            guard()
            with np.load(prior(sp,i)) as a:
                z,m=codes(dict(world=a['world'][0],moves=a['moves'][0]))
                free=[j for j,x in enumerate(z) if tuple(x) not in used]
                if len(free)<2:continue
                take=rng.choice(free,2,replace=False)
                used.update(map(tuple,z[take]))
                row=dict(obs=a['obs'],pay=a['pay'],moves=m[take],world=z[take],base=i,indices=take)
            start=SEEDS[idx]+len(rows)*R*(2+L)
            tapes=[tables(native(level,start+j)) for j in range(R*(2+L))]
            for name in ('pots','stones'):
                field=np.stack([v[name] for v in tapes]).reshape(R,2+L,10,-1)
                row[name]=field[:,:2,:9]
                row['end_'+name]=field[:,2:,9]
            rows.append(row)
            if len(rows)==G:break
        assert len(rows)==G
        data={k:np.stack([r[k] for r in rows]) for k in rows[0]}
        assert len(set(map(tuple,data['obs'].reshape(G,-1))))==G
        assert (data['moves'][:,0]!=data['moves'][:,1]).any((1,2)).all()
        assert (data['pots'][:,:,0]!=data['pots'][:,:,1]).any((2,3)).all()
        path=D/(sp+'.npz')
        if not path.exists():write(path,**data)
        with np.load(path) as f:
            for k,v in data.items():np.testing.assert_array_equal(v,f[k])
        banks[sp]=data
    return banks
def flat(w,end):
    n=R*(L if end else 2)
    v={k:np.repeat(w[k],n*N,axis=0) for k in ('obs','pay')}
    v['moves']=np.repeat(w['moves'][:,None],n,axis=1).reshape(-1,8,6)
    for k,d in (('stones',3),('pots',12)):
        a=w['end_'+k].reshape(-1,1,d) if end else w[k].reshape(-1,9,d)
        v[k]=np.repeat(a,N,axis=0)
    return v
def runner(m):
    import jax,jax.numpy as j
    from prefix_model import Policy,Estimator,encode
    from parity_run import Mixture
    from official_env import mask,step,query,start
    est=Mixture(69) if m=='GMM4' else Estimator(m,69) if m in BASE[3:] else None
    def trial(p,w,k,slot,seed,memory,pref,empty):
        n=len(memory)
        def body(c,t):
            x,h=c
            q=query(w,x,slot,t).at[:,39].set(k/10.)
            ix=k*20+t
            valid=j.broadcast_to((j.arange(200)<ix)&((~empty)|(j.arange(200)>=180)),(n,200))
            r,a=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed),ix))
            if est is None:z=j.zeros((n,0,1))
            else:
                source=h if pref is None else h.at[:,:180].set(pref)
                args={} if m=='GMM4' else dict(noise=jax.random.normal(r,(n//N,1,69)))
                def draw(hh):
                    return est.apply(p['est'],hh,valid[::N],r,**args)
                z=jax.vmap(draw,in_axes=1,out_axes=1)(source.reshape(n//N,N,200,32)).reshape(n,1,69)
            logits=Policy(40,False).apply(p['policy'],h,valid,q,z)
            noise=j.repeat(jax.random.gumbel(a,(n//N,40)),N,axis=0)
            act=j.argmax(j.where(mask(q),logits+noise,-1e9),axis=-1)
            nxt,reward=step(w,x,slot,act)
            tr=j.concatenate([q,jax.nn.one_hot(act,40),j.full((n,1),t==19),reward[:,None]/15],1)
            return (nxt,h.at[:,ix].set(encode(p['polmem'],tr))),(act,reward)
        (_,h),out=jax.lax.scan(body,(start(w,slot),memory),j.arange(20))
        return h,out
    @jax.jit
    def prefix(p,w,seed):
        def one(mem,k):return trial(p,w,k,k,seed,mem,None,j.array(False))
        return jax.lax.scan(one,j.zeros((G*R*2*N,200,32)),j.arange(9))
    @jax.jit
    def branch(p,w,seed,memory,src,alt,empty):
        h=memory[src]
        return trial(p,w,9,0,seed,h,memory[alt,:180],empty)[1]
    return prefix,branch
def sources(arm):
    # Layout [pair, collection repeat, A/B, actual rule].
    a=np.arange(G*R*2*N).reshape(G,R,2,N)
    ix=np.repeat(a[:,:,0:1,:],L,axis=2).reshape(-1)
    same=ix+N
    wrong=same^1
    src={'Own':ix,'Same':same,'Empty':ix,'Wrong':wrong,'Z':same,'Read':wrong}[arm]
    alt={'Z':wrong,'Read':same}.get(arm,src)
    return src,alt,np.bool_(arm=='Empty')
def simulate(p,run,w,seed,m):
    memory,(act,rew)=run[0](p,flat(w,False),seed)
    data=dict(action=np.asarray(act).transpose(2,0,1),reward=np.asarray(rew).transpose(2,0,1))
    last=flat(w,True)
    for arm in arms(m):
        guard()
        src,alt,empty=sources(arm)
        a,r=run[1](p,last,seed,memory,src,alt,empty)
        data[arm+'_action']=np.asarray(a).T
        data[arm+'_reward']=np.asarray(r).T
        data[arm+'_source']=np.stack((src,alt))
    return data
def replay(w,a,reward):
    x=w['stones'].copy()
    pots=w['pots'].copy()
    assert a.shape==reward.shape==(*x.shape[:2],20) and np.isin(a,np.arange(40)).all()
    expected=np.zeros_like(a)
    for t in range(20):
        i,k=np.where(a[:,:,t]>0)
        h,c=np.divmod(a[i,k,t]-1,13)
        stone=x[i,k,h]
        assert (stone<8).all()
        d=c>0
        col=pots[i[d],k[d],c[d]-1]
        assert (col>=0).all()
        x[i[d],k[d],h[d]]=w['moves'][i[d],stone[d],col]
        pots[i[d],k[d],c[d]-1]=-1
        x[i[~d],k[~d],h[~d]]=8
        expected[i[~d],k[~d],t]=w['pay'][i[~d],stone[~d]]
    np.testing.assert_array_equal(reward,expected)
def inspect(r,w,s,m,sp):
    assert (r['seed'],r['method'],r['split'],r['eval_seed'])==(s,m,sp,ES+SPLITS.index(sp))
    assert r['protocol']==digest(PLAN) and r['bank']==digest(D/(sp+'.npz'))
    np.testing.assert_array_equal(r['world'],w['world'])
    replay(flat(w,False),r['action'],r['reward'])
    np.testing.assert_array_equal(r['action'][::2,0,0],r['action'][1::2,0,0])
    end=flat(w,True)
    first=r['reward'][sources('Own')[0]].sum(2)
    traces={}
    for arm in arms(m):
        src,alt,empty=sources(arm)
        np.testing.assert_array_equal(r[arm+'_source'],np.stack((src,alt)))
        assert (src//4==np.arange(B)//(2*L)).all()
        replay(end,r[arm+'_action'][:,None],r[arm+'_reward'][:,None])
        traces[arm]=np.column_stack((first,r[arm+'_reward'].sum(1)))
    np.testing.assert_array_equal(r['Same_action'][::2,0],r['Wrong_action'][1::2,0])
    np.testing.assert_array_equal(r['Same_action'][1::2,0],r['Wrong_action'][::2,0])
    np.testing.assert_array_equal(r['Empty_action'][::2,0],r['Empty_action'][1::2,0])
    return traces

def decision(st):
    a=st['OOD']['FM/Same-Wrong']
    n=st['OOD']['FM/Same-Own']
    if abs(n['mean'])>.5 or not n['lo']<=0<=n['hi']:return 'on hold · history-swap control under the same rule not passed'
    if a['hi']<.5:return 'below threshold · FM rule-consistency effect under the practical size'
    if a['mean']>=.5 and a['lo']>0 and min(a['seeds'])>0 and st['ID']['FM/Same-Wrong']['mean']>0:
        if st['OOD']['FM/Same-Empty']['lo']>0:return 'rule-consistency effect and gain from history itself: candidate'
        return 'rule-consistency effect candidate · gain from history itself on hold'
    return 'on hold · FM rule-consistency effect uncertain'

def publish(traces):
    ix=np.random.default_rng(BS).integers(G,size=(10000,G))
    def stat(x):
        y=x.mean(0)
        lo,hi=np.percentile(y[ix].mean(1),[2.5,97.5])
        return dict(mean=y.mean(),lo=lo,hi=hi,seeds=x.mean(1).tolist())
    stats={};episodes=[];paired=[];summary=[];jobs=[]
    for sp in SPLITS:
        q=stats[sp]={};scores={};last={};gap={}
        for m in BASE:
            for arm in arms(m):
                y=np.stack([traces[s,m,sp][arm] for s in SS])
                key=m+'/'+arm
                scores[key]=y.sum(2).reshape(3,G,-1).mean(-1)
                last[key]=y[:,:,9].reshape(3,G,-1).mean(-1)
                q[key+'/cumulative']=stat(scores[key])
                q[key+'/final']=stat(last[key])
                for seed,curve in zip((*SS,'mean'),[*y.mean(1),y.mean((0,1))]):
                    for h in range(10):
                        episodes.append(f'|{sp}|{key}|{seed}|{h+1}|{curve[h]:.5f}|—|—|{curve[:h+1].sum():.5f}|—|—|—|')
                summary.append(f"|{sp}|{key}|{last[key].mean():.4f}|{scores[key].mean():.4f}|—|—|")
            for arm in arms(m):
                if arm!='Same':
                    z=last[m+'/Same']-last[m+'/'+arm]
                    np.testing.assert_array_equal(z,scores[m+'/Same']-scores[m+'/'+arm])
                    q[m+'/Same-'+arm]=stat(z)
                    if arm=='Wrong':gap[m]=z
        for m in BASE:
            if m!='FM':q['FM-'+m+'/gap']=stat(gap['FM']-gap[m])
            for ref in ('DPT','ASTEROID','Replay','FM'):
                if ref!=m:
                    for arm in ARMS:
                        q[m+'-'+ref+'/'+arm+'/cumulative']=stat(scores[m+'/'+arm]-scores[ref+'/'+arm])
        for k,v in q.items():
            paired.append(f"|{sp}|{k}|{v['mean']:.5f}|[{v['lo']:.5f}, {v['hi']:.5f}]|"+' / '.join(f'{x:.5f}' for x in v['seeds'])+'|—|—|')
    dec=decision(stats)
    write(D/'statistics.json',**stats)
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    desc='Cost, budget and violation rate are undefined. 95% intervals from 10,000 resamples of 24 pairs after averaging fixed seeds. gap is Same−Wrong, final is episode 10, cumulative is the cumulative Return. For within-policy intervention differences, the last-episode and cumulative differences are equal.'
    (D/'episodes.md').write_text('\n'.join(['# E298 · All episodes','',rules,'',desc,'','|Split|Policy|Seed|Episode|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|',*episodes])+'\n')
    (D/'contrasts.md').write_text('\n'.join(['# E298 · Paired differences','',rules,'',desc,'','|Split|Metric|Mean|Interval|52 / 53 / 54|Cost|Violation rate|','|---|---|---|---|---|---|---|',*paired])+'\n')
    a=stats['OOD']['FM/Same-Wrong']
    lines=['# E298 · Rule-consistency control for the actual Alchemy policy','',dec,'',
        f"Primary contrast OOD FM Same−Wrong {a['mean']:+.5f} [{a['lo']:+.5f}, {a['hi']:+.5f}], practical threshold +0.50.",
        rules,desc,'[All episodes](E298/episodes.md) · [Paired differences](E298/contrasts.md)','',
        '|Split|Policy/condition|Episode-10 Return|Cumulative Return|Mean Cost|Episode violation rate|','|---|---|---|---|---|---|',*summary,
        '','|Split|Paired difference|Cumulative Return difference|95% interval|52 / 53 / 54|Cost|Violation rate|','|---|---|---|---|---|---|---|',
        *[v for v in paired if '/Same-' in v or '/gap|' in v]]
    for m in BASE:
        for arm in arms(m):
            for s in SS:
                curve=[dict(episode=i+1) for i in range(10)]
                for sp in SPLITS:
                    y=traces[s,m,sp][arm].mean(0)
                    for i,row in enumerate(curve):
                        row[sp+'/episode']=i+1
                        row[sp+'/return']=float(y[i])
                        row[sp+'/cumulative_return']=float(y[:i+1].sum())
                md,rr=package('E298','Alchemy consistency','Wrong',m+'_'+arm,s,curve,eval_seed=[ES,ES+1],K=10,H=20,
                    retained_history=arm!='Empty',trials_per_split=B,rules=rules,intervention=arm,policy=m)
                md['job_type']='eval'
                md['config'].update(comparison_suite='alchemy_consistency',comparison_variable='prefix_rule',training_budget='E209 frozen')
                jobs.append((md,rr))
    assert len(jobs)==90
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E298',lines,dec,paths(),lambda:jobs)
    log(dec)
def pipeline():
    guard(True)
    banks=prepare()
    import jax
    from prefix_run import load_model
    assert jax.default_backend()=='cpu'
    traces={}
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
                    data=dict(**simulate(par,run,w,seed,m),world=w['world'],protocol=digest(PLAN),
                              bank=digest(D/(sp+'.npz')),seed=s,method=m,split=sp,eval_seed=seed)
                    inspect(data,w,s,m,sp)
                    write(p,**data)
                with np.load(p) as f:traces[s,m,sp]=inspect(f,w,s,m,sp)
                log(f'{s} {m} {sp} history and branches verified')
    guard(True)
    assert set((ROOT/'raw').glob('E298-*.npz'))==set(paths())
    if not (D/'check.json').exists():publish(traces)
    else:assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths()}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E298','E298')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E298-*.npz'))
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
