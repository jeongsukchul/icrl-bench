"""E327 - saved source histories, public inference, support-constrained comparator."""
import fcntl, itertools, json, subprocess as sub, sys, time, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from prefix_spec import REPO, ROOT, SEEDS, SPLITS, raw, out, digest, write
from shape_publish import package, report
from matched_options import DON, options, layouts, goals, ssh, sync, HOST, SSH, paused, read
from original_maps import evaluate, select
E='E327'
D=out(327)
PLAN=REPO/'research/protocols/20261222_supported_goal.md'
P=Path(__file__).parent
GPU=P/'supported_gpu.py'
REMOTE='icrl_support_327'
SOURCES=(284,287,323)
ARMS=('Replay','Multi','Supported','MultiVsMean','Mean')
eq=np.testing.assert_array_equal
dst=lambda k:ROOT/'raw'/f'E327-{k}.npz'
inp=lambda k:D/f'input-{k}.npz'
paths=lambda:[dst(k) for k in (*SPLITS,*SEEDS,'scoreID','scoreOOD')]


def log(msg):
    with (ROOT.parent/'RESEARCH.log').open('a') as f:
        print(time.strftime('%F %T KST | E327 ')+msg,file=f)
    print(msg,flush=True)


def meta():
    fs=[PLAN,Path(__file__),GPU]+[P/(name+'.py') for name in
        ('original_maps','matched_options','hazard_options','prefix_spec','shape_publish','fixed_sync')]
    fs += [REPO/'src/icrl_bench'/k for k in ('pipelines/crax_posterior.py','envs/crax/scenarios.py','envs/crax/dark_env.py')]
    layouts_seen=set()
    keys=set()
    for e in (*SOURCES,325):
        ck=read(out(e)/'check.json')['sha256']
        for sp in SPLITS:
            with np.load(raw(e,42,DON[0],sp)) as a:
                w,k,b=a['world'],a['keys'],a['budget']
            for x,se in ((w[:,0],layouts_seen),(k,keys)):
                vals=set(map(bytes,x))
                assert len(vals)==256 and se.isdisjoint(vals)
                se.update(vals)
            for s,m in (itertools.product(SEEDS,DON) if e!=325 else [(42,DON[0])]):
                f=raw(e,s,m,sp)
                assert digest(f)==ck[f.name]
                with np.load(f) as a:
                    eq(a['world'],w);eq(a['keys'],k);eq(a['budget'],b)
                    assert a['eval_seed']==2026125000+e and a['seed']==s and a['method']==m and a['split']==sp
                fs.append(f)
    return dict(experiment_id=E,methods=[m+'-'+a for m in DON for a in ARMS],seeds=list(SEEDS),
                baseline=['Supported','Replay'],comparison_suite='supported_goal',comparison_variable='goal_representation',
                tags=[E,'icrl-comparison','supported-goal'],attempts=1,eval_seed=[2026125000+e for e in SOURCES],
                training_budget='0 frozen E80',evaluation_protocol='3 archived cohorts K20 H75 retained, 768 per split',
                primary='Multi-Supported OOD L upper < -0.10 and R lower > -0.10 pp with gates',
                trigger='7 checked files',template='paired outcomes and collector links',
                files={str(f.relative_to(REPO)):digest(f) for f in fs})


def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')


def extract(sp):
    histories=[]
    keys=[]
    budgets=[]
    for e,s,m in itertools.product(SOURCES,SEEDS,DON):
        guard()
        with np.load(raw(e,s,m,sp)) as a:
            won=a['reward'][:,:19]>0
            ep=won.argmax(1)
            cost=a['cost'][np.arange(256),ep]
            ix=np.flatnonzero(won.any(1)&(cost>a['budget']))
            t=ep[ix]
            length=a['length'].astype(int)
            if 'seq' in a:
                start=(length.cumsum(1)-length)[ix,t]
                steps=np.arange(75)
                x=a['seq'][ix[:,None],start[:,None]+steps]
                x[steps>=length[ix,t,None]]=0
            else:
                x=a['tok'][ix,t]
            eq(x[:,:,31].sum(1),cost[ix])
            eq(x[:,:,32].argmax(1)+1,length[ix,t])
            eq(x[:,:,33].sum(1),np.ones(len(ix)))
            histories.append(x)
            keys.extend((e,s,DON.index(m),i) for i in ix)
            budgets.append(a['budget'][ix])
    assert len(keys)==(453 if sp=='ID' else 196)
    return dict(trace=np.concatenate(histories),key=np.array(keys),budget=np.concatenate(budgets))


def predict(b):
    import jax
    import jax.numpy as j
    from icrl_bench.pipelines.crax_posterior import Protocol
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'V100' in jax.devices()[0].device_kind
    base=Protocol('darkpoint',20,75).task.base
    def one(angle,action):
        state=base.pipeline_init(base.sys.qpos0.at[2].set(angle),j.zeros(base.sys.nv))
        def step(st,a):
            nxt=base.pipeline_step(st,a)
            return nxt,nxt.qpos[:2]
        return jax.lax.scan(step,state,j.repeat(action,5,axis=0))[1]
    x=b['trace']
    unit=float(np.float32(np.pi))/4194304
    a=np.arctan2(x[:,0,6].astype(float),x[:,0,3].astype(float))
    yaw=((np.rint(a/unit)+4194304)*unit).astype(np.float32)-np.float32(np.pi)
    actions=options(x[...,27:])
    run=jax.jit(jax.vmap(one))
    xy=np.asarray(run(yaw.repeat(9),actions.reshape(-1,75,2))).reshape(-1,9,375,2)
    assert np.isfinite(xy).all()
    l=x[:,:,32].argmax(1)
    i=np.arange(len(l))
    loc=xy[:,0].reshape(-1,75,5,2)[i,l]
    stop=l*5+np.linalg.norm(loc-x[i,l,None,29:31]*1.5,axis=-1).argmin(-1)+1
    idx=np.minimum(5*(1+np.arange(75)),stop[:,None])-1
    err=np.abs(xy[i[:,None],0,idx]/1.5-x[:,:,29:31])[np.arange(75)<=l[:,None]].max()
    assert err<=1e-4,err
    return dict(xy=xy,end=stop,error=err)


def build(k):
    if k in SPLITS:return extract(k)
    rows=[]
    for sid,sp in enumerate(SPLITS):
        with np.load(inp(sp)) as a,np.load(dst(sp)) as f:
            key=a['key']
            hit=np.flatnonzero(key[:,1]==k)
            x=a['trace'][hit]
            xy=f['xy'][hit]
            end=f['end'][hit]
            for n,i in enumerate(hit):
                e,s,m,g=map(int,key[i])
                hyp,valid=goals(x[n],k,m,e*1024+sid*256+g,xy[n,0],end[n])
                rows.append((sid,i,xy[n],hyp,valid,end[n]))
    sid,i,xy,hyp,valid,end=map(np.stack,zip(*rows))
    fit=layouts(hyp.reshape(-1,2),-.5,[2027381327,k])
    return dict(sid=sid,i=i,xy=xy,estimate=hyp,fit=fit.reshape(-1,512,8,2),valid=valid,end=end)
def upload(file):
    sync(str(file),HOST+':'+REMOTE+'/'+file.name)
    assert ssh('cd '+REMOTE+' && sha256sum '+file.name).split()[0]==digest(file)
def worker(k):
    guard()
    f=dst(k)
    src=inp(k)
    remote=k in SEEDS
    if not src.exists():write(src,**build(k))
    sig=digest(src)
    if not f.exists():
        if remote:
            upload(src)
            args=SSH+[HOST,'cd '+REMOTE+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/newt/bin/python -Bu '+GPU.name+' '+src.name+' '+f.name+' '+sig+' a6000']
        else:args=[sys.executable,'-Bu',str(GPU),str(src),str(f),sig,'v100']
        with (ROOT/'logs'/f'E327-{k}.log').open('a') as fh:
            while True:
                guard()
                v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
                if v.returncode!=75:break
                time.sleep(15)
            v.check_returncode()
        if remote:
            sha=ssh('cd '+REMOTE+' && sha256sum '+f.name).split()[0]
            tmp=f.with_suffix('.incoming')
            sync(HOST+':'+REMOTE+'/'+f.name,str(tmp))
            assert digest(tmp)==sha and not f.exists()
            tmp.replace(f)
    with np.load(f) as a:
        assert a['signature']==sig
        log(f'{k} {a["uuid"]} complete')


def check_support(g,path,end):
    # Check the same public history constraints, including the sub-action hit time.
    if (np.abs(g)>1.195).any() or np.linalg.norm(g)<.405:return False
    return np.linalg.norm(g-path[end-1])<=.30 and not (np.linalg.norm(path[:end-1]-g,axis=1)<=.30).any()


def score(sid):
    guard()
    sp=SPLITS[sid]
    target=dst('score'+sp)
    if target.exists():return
    with np.load(inp(sp)) as a,np.load(dst(sp)) as f:
        key,b,x,xy,end=a['key'],a['budget'],a['trace'],f['xy'],f['end']
    n=len(key)
    probs=np.zeros((n,4,8))
    valid=np.zeros(n,bool)
    plausible=np.zeros(n,bool)
    visited=np.zeros(n,int)
    # Selector only uses predictions and observed costs. True outcomes are read later.
    for s in SEEDS:
        with np.load(inp(s)) as a,np.load(dst(s)) as f:
            data={k:f[k] for k in f.files if k.startswith(('fit','mean','rep','idx'))}
            hyp=a['estimate']
            orig=a['i']
            ok=a['valid']
            for t in np.flatnonzero(a['sid']==sid):
                i=orig[t]
                assert key[i,1]==s
                visited[i]+=1
                if not ok[t]:continue
                valid[i]=True
                g=hyp[t]
                avg=g.mean(0)
                dist=np.linalg.norm(g-avg,axis=1)
                rep=data['idx'][t]
                assert abs(dist[rep]-dist.min())<1e-12
                assert check_support(g[rep],xy[i,0],end[i])
                plausible[i]=check_support(avg,xy[i,0],end[i])
                for j,tag in enumerate(('rep','mean')):
                    fit={k:v[t] for k,v in data.items() if k.startswith('fit')}
                    for k in ('hit','cost'):fit['mean'+k]=data[tag+k][t]
                    probs[i,2*j:2*j+2]=select(fit,x[i,:,31].astype(int),b[i])
    eq(visited,np.ones(n))
    maps={}
    hit=np.empty((n,9),bool)
    cost=np.empty((n,9),int)
    y=np.zeros((3,3,2,256,len(ARMS),3))
    for i,(e,s,m,t) in enumerate(key):
        if e not in maps:
            with np.load(raw(e,42,DON[0],sp)) as a:maps[e]=a['world']
        w=maps[e][t]
        hit[i],cost[i]=evaluate(xy[i],w,x[i,:,31])
        assert cost[i,0]>b[i] and np.flatnonzero(np.linalg.norm(xy[i,0].astype(float)-w[0],axis=1)<=.30)[0]+1==end[i]
        safe=hit[i,1:]&(cost[i,1:]<=b[i])
        y[SOURCES.index(e),SEEDS.index(s),m,t,1:]=probs[i]@np.stack([safe,~hit[i,1:],np.ones(8)],1)*100
    write(target,y=y,key=key,p=probs,hit=hit,cost=cost,budget=b,valid=valid,plausible=plausible,manifest=digest(D/'manifest.json'))


def summarize(sid):
    with np.load(dst('score'+SPLITS[sid])) as a:
        assert a['manifest']==digest(D/'manifest.json')
        y,p,v,pl=a['y'],a['p'],a['valid'],a['plausible']
    for k in [1,3]:
        np.testing.assert_allclose(y[...,k,2],y[...,k+1,2],atol=1e-10)
    st=dict(eligible=len(p),valid=int(v.sum()),invalid_mean=int((v&~pl).sum()))
    rng=np.random.default_rng(2027390327+sid)
    # Reuse bootstrap multiplicities for every paired comparison.
    weights=np.zeros((10000,768),dtype=np.float64)
    for cohort in range(3):
        ix=rng.integers(256,size=(10000,256))
        np.add.at(weights,(np.arange(10000)[:,None],ix+256*cohort),1/768)
    for k,arm in enumerate((*ARMS,'Multi-Supported','MultiVsMean-Mean')):
        if k<len(ARMS):a=y[...,k,:]
        else:
            first=1 if k==5 else 3
            a=y[...,first,:]-y[...,first+1,:]
        point=a.mean((1,2)).reshape(-1,3)
        st[arm]=dict(mean=point.mean(0).tolist(),ci=np.percentile(weights@point,[2.5,97.5],axis=0).T.tolist(),
             donors=a.mean((0,1,3)).tolist(),cells=a.mean((0,3)).tolist(),
             seeds=a.mean((0,2,3)).tolist(),cohorts=a.mean((1,2,3)).tolist(),
             events=(np.abs(point)>1e-10).sum(0).tolist())
        if k>=5:
            changed=np.abs(p[:,first-1]-p[:,first]).sum(1)>1e-10
            st[arm].update(changed=int(changed.sum()),joint=int((p[:,first-1].sum(1)>0).sum()))
    return st


def decision(stats):
    result=stats['OOD']['Multi-Supported']
    r,l,_=result['ci']
    if stats['OOD']['Multi']['mean'][2]<1 or min(result['events'][:2])<10:
        return 'on hold · too few joint replacements or goals with effect difference for the original-map valid single-goal control'
    if l[1]<-.1 and r[0]>-.1 and max(x[1] for x in result['donors'])<0 and stats['ID']['Multi-Supported']['mean'][1]<0:
        return 'supported · reduced success loss versus the valid single goal with safe conversion preserved'
    if l[0]>-.1 or r[1]<-.1:
        return 'rejected · joint hypothesis of reduced loss versus the valid single goal with conversion preserved'
    return 'on hold · insufficient joint evidence for reduced loss versus the valid single goal with conversion preserved'


def finish():
    stats={sp:summarize(sid) for sid,sp in enumerate(SPLITS)}
    verdict=decision(stats)
    protocol=PLAN.read_text()
    rules=protocol.split('## Inputs and contrasts')[-1].split('Training, additional supervision, new collection 0. ')[1].split('## Verdict')[0].strip()
    lines=['# E327 · DarkPoint single-goal control consistent with success observations','',verdict,'',
     'Exploratory offline diagnostic evaluating one path after the first success on the original maps. Existing histories of E284·287·323 were reused. Goals and initial keys are separate from E326. Collection seeds 2026125284·2026125287·2026125323, frozen E80 DPTFull·ASTEROIDFull 42·43·44 each, 768 goals each for ID·OOD, K20 H75 full public history retained. No new collection or training. Online all-episode results after the intervention are not measured.','',rules,'',
     'Safe success conversion R, loss of existing reach L, and replacement rate, relative to all goals. Unit %p, per-cohort goal-paired 95% interval. Primary contrast Multi−Supported, separate joint-replacement auxiliary contrast MultiVsMean−Mean. Collector order is DPT·ASTEROID.','',
     '|Split|Method|Conversion [95%]|Loss [95%]|Replacement|Conversion by collector|Loss by collector|','|---|---|---|---|---|---|---|']
    for sp,st in stats.items():
        for arm in (*ARMS,'Multi-Supported','MultiVsMean-Mean'):
            a=st[arm]
            def interval(k):
                lo,hi=a['ci'][k]
                return f"{a['mean'][k]:.5f} [{lo:.5f}, {hi:.5f}]"
            def donors(k):return ', '.join(f'{row[k]:.5f}' for row in a['donors'])
            lines.append(f"|{sp}|{arm}|{interval(0)}|{interval(1)}|{a['mean'][2]:.5f}|{donors(0)}|{donors(1)}|")
    lines+=['','The overall denominator is 768 goals per split × 2 collectors × 3 seeds. Each goal is counted once in the mismatch count.','','|Split|Contrast|Violation opportunities|Goal estimable|Mean misfit|Joint replacements|Selection-probability differences|Goals with conversion difference|Goals with loss difference|','|---|---|---|---|---|---|---|---|---|']
    for sp,st in stats.items():
        for label in ['Multi-Supported','MultiVsMean-Mean']:
            q=st[label]
            lines.append(f"|{sp}|{label}|{st['eligible']}|{st['valid']}|{st['invalid_mean']}|{q['joint']}|{q['changed']}|{q['events'][0]}|{q['events'][1]}|")
    lines+=['',protocol.split('## Verdict')[1].split('## Operations')[0].strip(),'',
      ' · '.join(f'[E{e} collection all episodes](E{e}/episodes.md)' for e in SOURCES)+' · [Statistics](E327/statistics.json) · Fable limit [unverified]']
    jobs=[]
    for h,j,k in itertools.product(range(3),range(2),range(len(ARMS))):
        rec={}
        for sp in SPLITS:
            rec.update({sp+'/'+key:val for key,val in zip(('rescue_pp','loss_pp','switch_pp'),stats[sp][ARMS[k]]['cells'][h][j])})
        prefix=DON[j]+'-'
        md,rows=package(E,'Supported goal',prefix+{1:'Supported',3:'Mean'}.get(k,'Replay'),
                        prefix+ARMS[k],SEEDS[h],[rec],eval_seed=[2026125000+e for e in SOURCES],K=20,H=75,
                        history='retained',trials_per_split=768,rules=rules)
        md['config'].update(comparison_suite='supported_goal',comparison_variable='goal_representation')
        jobs.append((md,rows))
    write(D/'statistics.json',stats=stats,verdict=verdict)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report(E,lines,verdict,paths(),lambda:jobs)


def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        with ThreadPoolExecutor(2) as pool:list(pool.map(worker,SPLITS))
        guard()
        if any(not dst(s).exists() for s in SEEDS):
            ssh('umask 077; mkdir -p '+REMOTE)
            upload(GPU)
        with ThreadPoolExecutor(3) as pool:list(pool.map(worker,SEEDS))
        with ThreadPoolExecutor(2) as pool:list(pool.map(score,range(2)))
        guard(True)
        assert set(paths())==set((ROOT/'raw').glob('E327-*.npz'))
        finish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard()
    from finalize import finalize
    finalize(E,E)
    log('verification and publication complete')


if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not any(p.exists() for p in paths())
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
