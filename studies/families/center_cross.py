"""E277. Frozen estimators crossed with archived success histories, no action evaluation."""
import fcntl,itertools,json,os,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import darkpoint_center as prev
from prefix_spec import REPO,ROOT,SEEDS,SPLITS,digest,out,raw,write
from main_review_watch import paused
from shape_publish import package,report
D=out(277)
PLAN=REPO/'research/protocols/20261222_estimator_history_cross.md'
DON=prev.DON
HEAD=('Gaussian','FM')
SIZE={'ASTEROIDFull':{'ID':89,'OOD':64},'DPTFull':{'ID':29,'OOD':26}}
BS=2026141277
read=prev.read

def log(msg):
    line=time.strftime('%F %T KST')+' | E277 '+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)

def meta():
    p=Path(__file__).parent
    paths=[Path(__file__),PLAN,out(276)/'check.json',out(276)/'manifest.json',p/'prefix_spec.py',p/'common.py',p/'shape_publish.py',p/'reward_transfer.py']
    return dict(experiment_id='E277',attempt=1,baseline='Gaussian',methods=list(HEAD),controls=list(DON),
        comparison_suite='estimator_history_cross',comparison_variable='estimator_vs_collector_seed',
        seeds=list(SEEDS),collector_seeds=list(SEEDS),training_budget='frozen E123 2000 updates; zero new labels or updates',
        evaluation_protocol='E124 common maps, public prefix immediately before/after first success by k=19',
        eval_seed=prev.ES,bootstrap_seed=BS,K=20,H=75,retained_history=True,trials_per_split=256,eligible=SIZE,
        tags=['icrl-comparison','E277','diagnostic'],expected=12,trigger='12 verified panels and original diagonal checks',
        template='M H paired map contrasts and cell errors',sha256={str(x.relative_to(REPO)):digest(x) for x in paths})

def guard(full=False):
    if paused(D) or paused(prev.D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    assert os.environ['JAX_PLATFORMS']=='cpu' and not os.environ['CUDA_VISIBLE_DEVICES']
    assert read(D/'manifest.json')==meta() and digest(D/'registered.md')==digest(PLAN)
    if full:
        prev.guard(True)
        checks=read(out(276)/'check.json')['sha256']
        assert len(checks)==84
        for name,v in checks.items():assert digest(ROOT/'raw'/name)==v

def inputs(d,sp):
    a=[prev.history(s,sp,d) for s in SEEDS]
    ids=[b['index'][b['keep']] for b in a]
    maps=np.array(sorted(set.intersection(*map(set,ids))),dtype=int)
    assert len(maps)==SIZE[d][sp]
    rows=[]
    for s,b,ix in zip(SEEDS,a,ids):
        with np.load(prev.path(s,sp,d,'FF')) as f:
            np.testing.assert_array_equal(ix,f['index'])
            np.testing.assert_array_equal(f['world'],b['worlds'][ix])
        np.testing.assert_array_equal(b['worlds'],a[0]['worlds'])
        r=np.searchsorted(b['index'],maps)
        np.testing.assert_array_equal(b['index'][r],maps)
        l=b['lengths'][r,:2]
        np.testing.assert_array_equal(l[:,0]+1,l[:,1])
        assert np.all(b['seq'][r,l[:,0],-1]==1)
        rows.append(r)
    return a,maps,rows

def compute(d,sp,s,data,fn):
    from prefix_world import key
    from reward_fit import model
    a,maps,rows=data
    loc=rows[0]
    y=np.full((3,2,2,len(maps),32,2),np.nan,np.float32)
    params=[model(80,s,m) for m in HEAD]
    for j,b in enumerate(a):
        guard()
        for step in range(2):
            for chunk in np.unique(loc//32):
                i=int(chunk*32)
                ix=np.flatnonzero(loc//32==chunk)
                q=loc[ix]-i
                r=rows[j][ix]
                x=np.zeros((32,1500,34),np.float32)
                l=np.ones(32,np.int32)
                l[q]=b['lengths'][r,step]
                x[q]=np.where(np.arange(1500)[None,:,None]<l[q,None,None],b['seq'][r],0)
                assert not np.any(x[np.arange(1500)[None,:]>=l[:,None]])
                assert (x[q,:,-1].sum(1)==step).all()
                rng=key(prev.ES+SPLITS.index(sp),i+DON.index(d)*5000)
                for k,m in enumerate(HEAD):
                    y[j,step,k,ix]=np.asarray(fn[m](params[k],x,l,rng))[:,:,:2][q]
    return y

def info(d,sp,s,data):
    a,maps,rows=data
    return dict(seed=s,donor=d,split=sp,protocol=digest(PLAN),maps=maps,rows=np.stack(rows),
        lengths=np.stack([b['lengths'][r,:2] for b,r in zip(a,rows)]),goal=a[0]['worlds'][maps,0]/1.5,
        methods=np.array(HEAD),collectors=np.array(SEEDS))

def verify(path,expected):
    with np.load(path) as f:
        assert set(f.files)==set(expected)|{'draws'}
        for name,v in expected.items():np.testing.assert_array_equal(f[name],v)
        y=f['draws']
    assert y.shape==(3,2,2,len(expected['maps']),32,2) and np.isfinite(y).all()
    if expected['seed']==42:
        for k,m in enumerate(HEAD):
            with np.load(raw(124,42,'DarkPointFull'+m,expected['split'])) as z:
                for t in (0,1):
                    ref=z[expected['donor']+f'_draws{t}'][expected['rows'][0],0]
                    np.testing.assert_allclose(y[0,t,k],ref,atol=.0002,rtol=0)
    return ((y.mean(axis=-2,dtype=float)-expected['goal'])**2).mean(-1)

def effects(a):
    # estimator x collector x common map
    assert a.shape[:2]==(3,3)
    model=a[2]-a[:2].mean(0)
    history=a[:,2]-a[:,:2].mean(1)
    return np.stack([model.mean(0),history.mean(0)],1),model.mean(1),history.mean(1)

def summarize(a):
    x,ms,hs=effects(a)
    m,h=x.mean(0)
    rng=np.random.default_rng(BS)
    bm,bh=x[rng.integers(len(x),size=(10000,len(x)))].mean(1).T
    bounds=np.quantile([bm,bh,bm-abs(bh),bh-abs(bm)],[.025,.975],axis=1).T
    return dict(M=m,H=h,by_collector=ms.tolist(),by_model=hs.tolist(),bounds=bounds.tolist())

def decide(v):
    b=v['bounds']
    if v['M']>=.02 and b[2][0]>0 and min(v['by_collector'])>0:return 'check estimator seed first'
    if v['H']>=.02 and b[3][0]>0 and min(v['by_model'])>0:return 'check collection history first'
    if max(b[0][1],b[1][1])<.02:return 'stop scaling the two positive main effects on common maps'
    return 'separation on hold'

def finish(errors,paths):
    stats={};entries=[]
    title=['# E277 · DarkPoint cross diagnostic of frozen estimator and collection history','',
        'An exploratory analysis decided after seeing the large difference in E276 44. The primary contrast is just after the first success for ASTEROIDFull OOD. As an offline diagnostic, rollout performance was not measured. [Seed cross table](E277/cells.md) · [Check](E277/check.json)','',
        'M is the error gap at estimator 44 − the mean gap of estimators 42·43. H is the same difference over collector seeds. Each gap is FM center error − Gaussian center error; a positive value means the Gaussian goal center is more accurate. Intervals are 95% map-level resamples with seeds fixed.','',
        '|Source|Split|Maps|Success transition|M|H|M−abs(H) interval|H−abs(M) interval|','|---|---|---|---|---|---|---|---|']
    table=['# E277 · Mean squared center error per map','',
        'Mean over the two components of goal xy/1.5. [ground-truth reference] The true goal was used for the post-hoc error. [Registration](registered.md)','',
        '|Source|Split|Maps|Success transition|Estimator seed|Collection seed|Gaussian|FM|FM−Gaussian|','|---|---|---|---|---|---|---|---|---|']
    def interval(pair):return '[%+.5f, %+.5f]'%tuple(pair)
    for d in DON:
        stats[d]={}
        for sp in SPLITS:
            stats[d][sp]={}
            v=errors[d,sp]
            n=SIZE[d][sp]
            assert v.shape==(3,3,2,2,n)
            a=v[:,:,:,1]-v[:,:,:,0]
            for t,name in enumerate(('just before','just after')):
                r=summarize(a[:,:,t])
                stats[d][sp][name]=r
                b=r['bounds']
                title.append(f"|{d}|{sp}|{n}|{name}|{r['M']:+.5f} {interval(b[0])}|{r['H']:+.5f} {interval(b[1])}|{interval(b[2])}|{interval(b[3])}|")
                for i,j in itertools.product(range(3),repeat=2):
                    g,f=v[i,j,t].mean(1)
                    table.append(f'|{d}|{sp}|{n}|{name}|{SEEDS[i]}|{SEEDS[j]}|{g:.6f}|{f:.6f}|{f-g:+.6f}|')
            delta=effects(a[:,:,1]-a[:,:,0])[0].mean(0)
            stats[d][sp]['change']=delta.tolist()
        for k,m in enumerate(HEAD):
            for i,s in enumerate(SEEDS):
                rows=[]
                for t in range(2):
                    row={'phase':t}
                    for sp in SPLITS:
                        r=errors[d,sp][i,:,t,k].mean(1)
                        row[sp+'/goal_mse']=float(r.mean())
                        for j,c in enumerate(SEEDS):row[f'{sp}/collector_{c}']=float(r[j])
                    rows.append(row)
                cfg,_=package('E277','Frozen estimator cross',d+'Gaussian',d+m,s,rows,K=20,H=75,donor=d,eval_seed=prev.ES,history='public before and after first hit',trials_per_split=256)
                cfg['config'].update(comparison_suite='estimator_history_cross',comparison_variable='estimator_vs_collector_seed',training_budget='frozen 2000 updates; no new training')
                entries.append((cfg,rows))
    main=stats['ASTEROIDFull']['OOD']
    result=main['just after']
    verdict=decide(result)
    title.insert(2,'**'+verdict+'**\n')
    title+=['','Estimator difference in the primary contrast by collection seed 42·43·44 '+', '.join(f'{x:+.5f}' for x in result['by_collector'])+
            '. History difference by estimator seed '+', '.join(f'{x:+.5f}' for x in result['by_model'])+'.',
            'Primary contrast change from just before to just after: M %+.5f, H %+.5f. The success transition includes both position and reward.'%tuple(main['change']),'',PLAN.read_text().split('## Data and controls')[1].split('## Publication')[0]]
    assert len(entries)==len(paths)==12
    (D/'cells.md').write_text('\n'.join(table)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    write(D/'statistics.json',stats=stats,verdict=verdict)
    report('E277',title,verdict,paths,lambda:entries)
    log(verdict)

def pipeline():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    with (D/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard(True)
        errors={};paths=[];fn=None
        for d,sp in itertools.product(DON,SPLITS):
            data=inputs(d,sp)
            panel=[]
            for s in SEEDS:
                guard()
                path=raw(277,s,d,sp)
                cfg=info(d,sp,s,data)
                if not path.exists():
                    if fn is None:fn=prev.prepare_estimators()
                    y=compute(d,sp,s,data,fn)
                    temp=D/(path.name+'.part.npz')
                    write(temp,**cfg,draws=y)
                    verify(temp,cfg)
                    temp.replace(path)
                panel.append(verify(path,cfg))
                paths.append(path)
                log(f'{len(paths)}/12 {d} {sp} s{s} check')
            errors[d,sp]=np.stack(panel)
        guard(True)
        if (D/'check.json').exists():
            assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths}
        else:finish(errors,paths)
        guard()
        try:subprocess.run([sys.executable,__file__,'sync'],timeout=180,check=True)
        except Exception:traceback.print_exc()
        guard(True)
        from finalize import finalize
        finalize('E277','E277')
        log('Publication complete')

if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='register':
        assert not paused(D) and not list((ROOT/'raw').glob('E277-*.npz'))
        prev.guard(True)
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
    elif arg=='sync':
        from length_finish import publish,pending
        publish([e for e in read(D/'entries.json') if pending(e)])
    elif arg=='pipeline':pipeline()
    else:raise ValueError(arg)
