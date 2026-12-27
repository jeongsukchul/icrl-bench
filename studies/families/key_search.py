"""E286: train-only axis search, fixed attention at inference, conditional fresh evaluation."""
import fcntl,itertools,json,os,sys,subprocess,time,traceback
from pathlib import Path
import numpy as np
import delayed_reward as old
import collector_training as coll
from prefix_spec import REPO,ROOT,SPLITS,SEEDS,modeldir,out,raw,digest,write
from main_review_watch import paused
from shape_publish import package,report

D=out(286)
P=Path(__file__).parent
PLAN=REPO/'research/protocols/20261222_key_search.md'
ES,BS=2026125286,2026151286
DON=old.DON
FIT=('Search','Mask')
NAMES=(*FIT,'Joint','Shift','Origin','First')
JOBS=list(itertools.product(SPLITS,DON,SEEDS))
read=old.read
fitfile=lambda m:raw(286,0,m,'fit')
probe=lambda sp,d,s:raw(286,s,d+'Read',sp)
roll=lambda sp,d,s:raw(286,s,d,sp)
basepaths=[fitfile(m) for m in FIT]+[probe('Dev',DON[0],s) for s in SEEDS]
allpaths=basepaths+[f(*j) for j in JOBS for f in (roll,probe)]
rules=('[heuristic] Search picks, by per-map cross-validation at training time, among per-axis positive and negative scores of the public inputs and a uniform score, and solves a coordinate regression. '
       '[heuristic] Mask sets the reward to 0 in training and diagnosis and runs the same search. '
       '[heuristic] Shift cyclically moves the 19 terminal rewards of Search one episode later at evaluation. '
       '[heuristic] Origin is the origin at scoring, and [heuristic] First is the public outcome position of the first success at scoring. '
       '[heuristic] delayed is success by episode 18 then failure at 19, miss is undiscovered through 19, and all is everything. '
       '[ground-truth reference] Goal xy/1.5 is used only for supervision and scoring.')

def log(msg):
    line=time.strftime('%F %T KST | E286 ')+msg
    print(line,flush=True)
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)

def meta():
    sources=[Path(__file__),PLAN,P/'delayed_reward.py',P/'collector_training.py',P/'collector_pair.py',
             P/'shape_publish.py',P/'context_probe.py',P/'prefix_run.py',P/'prefix_model.py',P/'commit_gpu.sh',P/'device.sh']
    for e in (282,284,285):
        check=out(e)/'check.json'
        sources.append(check)
        files=([old.fitfile(t,'Full') for t in old.TS] if e==285 else
               [raw(e,s,DON[0],sp) for s in SEEDS for sp in SPLITS])
        for f in files:
            assert read(check)['sha256'][f.name]==digest(f)
            sources.append(f)
    for s,d in itertools.product(SEEDS,DON):
        f=modeldir(80,s)/(d+'.msgpack')
        assert read(f.with_suffix('.json'))['sha']==digest(f)
        sources.append(f)
    return dict(experiment_id='E286',attempt=1,comparison_suite='key_search',comparison_variable='fitting_procedure',
        methods=[*NAMES,*DON],baseline='Joint',seeds=list(SEEDS),joint_seeds=list(old.TS),eval_seed=ES,dev_seed=coll.ES,
        training_budget='768 histories, 2 deterministic 69x4+1 ridge fits',bootstrap=BS,K=20,H=75,retained_history=True,
        evaluation_protocol='dev gate E284 ID ASTEROIDFull then fresh worlds 256/split, episode 19',
        expected=[5,29],trigger='5 gate stop or 29 verified arrays',template='goal MSE, missing evidence and paired collector curves',
        tags=['icrl-comparison','E286','key_search'],sha256={str(f.relative_to(REPO)):digest(f) for f in sources})

def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert read(D/'manifest.json')==meta() and digest(PLAN)==digest(D/'registered.md')

def features(x):
    # Scores on each axis, extrema per training fold. Pad-free per-history reductions.
    return np.array([np.vstack([a.min(0),a.max(0)]) for a in x])

def key(idx,ext):
    w=np.zeros(34)
    if idx:
        j=(idx-1)//2
        span=ext[:,1,j].max()-ext[:,0,j].min()
        if span>0:w[j]=(1 if idx%2 else -1)*np.log(1425*99)/span
    return w

def pool(x,w):
    nz=np.flatnonzero(w)
    if not len(nz):return np.stack([a.mean(0) for a in x])
    j=nz.item()
    def single(a):
        score=a[:,j]*w[j]
        v=np.exp(score-score.max())
        return (v@a)/v.sum()
    return np.stack([single(a) for a in x])

def ridge(x,y):
    xc=x-x.mean(0)
    w=np.linalg.solve(xc.T@xc+np.eye(34),xc.T@(y-y.mean(0)))
    return np.column_stack([w.T,y.mean(0)-x.mean(0)@w])

def fit(m):
    path=fitfile(m)
    tr=[old.data(282,'ID',DON[0],s) for s in SEEDS]
    for a in tr:np.testing.assert_array_equal(a[2],tr[0][2])
    x=[v[:l].astype(float) for block,n,*_ in tr for v,l in zip(block,n)]
    y=np.concatenate([a[2][:,0] for a in tr]).astype(float)/1.5
    del tr
    if m=='Mask':
        for a in x:a[:,-1]=0
    ext=features(x)
    fold=np.arange(len(x))%4
    if not path.exists():
        scores=[]
        for i in range(69):
            guard()
            pred=np.empty_like(y)
            cache={}
            for k in range(4):
                mask=fold==k
                w=key(i,ext[~mask])
                if w.tobytes() not in cache:cache[w.tobytes()]=pool(x,w)
                z=cache[w.tobytes()]
                b=ridge(z[~mask],y[~mask])
                pred[mask]=z[mask]@b[:,:34].T+b[:,34]
            scores.append(np.square(pred-y).mean())
        pick=int(np.argmin(scores))
        q=key(pick,ext)
        b=ridge(pool(x,q),y)
        write(path,protocol=digest(PLAN),method=m,cv=scores,pick=pick,w=np.vstack([np.r_[q,0],b]))
        log(f'{m} training complete, candidate {pick}, map cross-validation MSE {scores[pick]:.6f}')
    with np.load(path) as z:
        assert z['protocol']==digest(PLAN) and z['method']==m
        assert z['cv'].shape==(69,) and np.isfinite(z['cv']).all()
        assert z['pick']==z['cv'].argmin()
        w=z['w']
        np.testing.assert_array_equal(w[0,:34],key(int(z['pick']),ext))
        r=pool(x,w[0,:34])
        a=np.column_stack([r,np.ones(len(r))])
        b=np.vstack([a,np.eye(35)[:34]])
        truth=np.vstack([y,np.zeros((34,2))])
        np.testing.assert_allclose(np.linalg.lstsq(b,truth,rcond=None)[0].T,w[1:],atol=1e-9)
        return w

def estimate(v,n,w):
    scores=v@w[0,:34]+w[0,34]
    scores[np.arange(v.shape[1])>=n[:,None]]=-np.inf
    a=np.exp(scores-scores.max(1,keepdims=True))
    r=np.einsum('ik,ikj->ij',a,v)/a.sum(1,keepdims=True)
    pred=r@w[1:,:34].T+w[1:,34]
    np.testing.assert_allclose(pred,old.numpy_read(w,v,n),atol=1e-8)
    return pred

def diagnostic(sp,d,s,weights):
    guard()
    dest=probe(sp,d,s)
    src=raw(284,s,d,'ID') if sp=='Dev' else roll(sp,d,s)
    with np.load(src) as a:
        n=a['length'][:,:19].sum(1).astype(int)
        x=a['seq'][:,:1425].astype(float)
        x[np.arange(1425)>=n[:,None]]=0
        ends=np.nonzero(x[:,:,-2])[1].reshape(256,19)
        idx=np.arange(256)
        r=a['reward'][:,:19]
        np.testing.assert_array_equal(r,x[idx[:,None],ends,-1])
        y=a['world'][:,0].astype(float)/1.5
    meta=dict(source=digest(src),protocol=digest(PLAN),truth=y,weights=[digest(fitfile(m)) for m in FIT],
              delayed=(r[:,:18].sum(1)>0)&(r[:,18]==0),miss=r.sum(1)==0)
    first=x[idx,ends[idx,r.argmax(1)],29:31]
    first[meta['miss']]=np.nan
    assert np.nanmax(np.linalg.norm(first-y,axis=1))<=.20001
    if not dest.exists():
        full=estimate(x,n,weights[0])
        joint=np.stack([estimate(x,n,w) for w in weights[2:]])
        x[idx[:,None],ends,-1]=np.roll(r,1,axis=1)
        shift=estimate(x,n,weights[0])
        x[:,:,-1]=0
        mask=estimate(x,n,weights[1])
        write(dest,**meta,pred=np.stack([full,mask,*joint,shift,np.zeros_like(y),first]))
    with np.load(dest) as z:
        for k,v in meta.items():np.testing.assert_array_equal(z[k],v)
        p=z['pred']
        assert p.shape==(8,256,2) and np.isfinite(p[:-1]).all()
        np.testing.assert_array_equal(first,p[-1])
        loss=np.square(p-y).mean(-1)
        return np.stack([loss[0],loss[1],loss[2:5].mean(0),*loss[5:]]),meta['delayed'],meta['miss']

def analyze(rows):
    res={}
    for label,sel in [('delayed',1),('miss',2),('all',0)]:
        masks=np.stack([r[sel] if sel else np.ones(256,bool) for r in rows])
        n=masks.sum(1)
        stat=res[label]=dict(n=n.tolist())
        if not n.min():continue
        e=np.stack([v[0][:6 if sel==1 else 5] for v in rows])
        cells=np.stack([v[:,k].mean(1) for v,k in zip(e,masks)])
        assert np.isfinite(cells).all()
        g=np.stack([e[:,1]-e[:,0],.5*e[:,4]-e[:,0],e[:,2]-e[:,0],e[:,3]-e[:,0],e[:,0]-e[:,2]],1)
        diff=np.stack([v[:,k].mean(1) for v,k in zip(g,masks)])
        ci=None
        if n.min()>=30:
            ix=np.random.default_rng(BS).integers(0,256,size=(10000,256))
            boot=sum((v*k)[:,ix].sum(2)/k[ix].sum(1) for v,k in zip(g,masks))/3
            ci=np.quantile(boot,[.025,.975],axis=1).T.tolist()
        stat.update(cells=cells.tolist(),mse=cells.mean(0).tolist(),diff=diff.mean(0).tolist(),G=diff[:,0].tolist(),ci=ci)
    return res

def eligible(a):
    if 'diff' not in a['delayed']:return False
    g,b,j=a['delayed']['diff'][:3]
    return g>=.01 and min(b,j,a['all']['diff'][0])>0

def classify(a):
    if any(not v.get('ci') for v in a.values()):return 'separated training on hold'
    hit=a['delayed']
    lower,upper=np.array(hit['ci'][:4]).T
    mlo,mhi=a['miss']['ci'][4]
    alo,ahi=a['all']['ci'][2]
    if hit['diff'][0]>=.01 and min(*lower,*hit['G'],alo)>0 and mhi<.01:return 'candidate for recovering goal memory through separated training'
    if mlo>=.01:return 'expansion stopped due to undiscovered loss'
    if upper[0]<.01 or min(*upper[1:],ahi)<=0:return 'separated training expansion stopped'
    return 'separated training on hold'

def verify(path,sp,d,s):
    with np.load(path) as z:
        assert z['seed']==s and z['method']==d and z['split']==sp and z['eval_seed']==ES
        assert z['protocol']==digest(PLAN)
        x=z['seq']
        for k,v in coll.c.stats(x).items():np.testing.assert_array_equal(z[k],v)
        assert np.all(z['length'][z['reward']==0]==75) and np.all(z['budget']>0)
        return {k:z[k] for k in ('world','keys','budget','reward','cost')}|dict(start=x[:,0,:27])

def worker(s):
    import jax
    guard(True)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'V100' in jax.devices()[0].device_kind
    assert s in SEEDS and eligible(read(D/'screen.json'))
    coll.ES=ES
    fn=None
    for sp,d in itertools.product(SPLITS,DON):
        guard()
        path=roll(sp,d,s)
        if not path.exists():
            if fn is None:fn=coll.collect_direct(s)
            a=fn(s,d,sp)
            tmp=D/(path.name+'.part.npz')
            write(tmp,**a,**coll.c.stats(a['seq']),seed=s,method=d,split=sp,eval_seed=ES,protocol=digest(PLAN))
            verify(tmp,sp,d,s)
            tmp.replace(path)
            log(f's{s} {sp} {d} collection verified')
        verify(path,sp,d,s)

def collect():
    todo=[s for s in SEEDS if any(not roll(sp,d,s).exists() for sp,d in itertools.product(SPLITS,DON))]
    running={}
    failed=[]
    while running or todo:
        guard()
        for gpu,(s,proc) in list(running.items()):
            if proc.poll() is None:continue
            del running[gpu]
            if proc.returncode==8:todo.append(s)
            elif proc.returncode:failed.append((s,proc.returncode))
        if failed:
            if not running:raise RuntimeError(failed)
        else:
            for gpu in (2,4,7,0):
                if not todo:break
                if gpu in running:continue
                s=todo.pop(0)
                with (ROOT/f'logs/E286-{s}.log').open('a') as f:
                    cmd=['bash',str(P/'commit_gpu.sh'),str(gpu),f'E286-{s}',Path(__file__).name]
                    running[gpu]=(s,subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT))
        if todo or running:time.sleep(5)
    with np.load(coll.c.prev.h.DATA) as z:seen=set(map(bytes,z['layout']))
    for e,sp in itertools.product((282,284),SPLITS):
        with np.load(raw(e,42,DON[0],sp)) as z:seen.update(map(bytes,z['world']))
    scenes={}
    curves={}
    for j in JOBS:
        sp,d,s=j
        a=verify(roll(*j),*j)
        for name in ('world','keys','budget','start'):
            np.testing.assert_array_equal(scenes.setdefault((sp,name),a[name]),a[name])
        curves[j]=coll.c.curve(a)
    for sp in SPLITS:
        maps=set(map(bytes,scenes[sp,'world']))
        assert len(maps)==256 and not seen&maps
        seen.update(maps)
    return curves

def publish_result(stats,curves,paths):
    passed=eligible(stats['Dev'])
    dec=classify(stats['ID_ASTEROIDFull']) if passed else 'separated training expansion stopped on development data'
    setting=('768 histories from the 256 maps of E282 ID ASTEROIDFull 42·43·44. K20 H75, public history kept across episodes, physics and budget restored, diagnostic input episodes 1–19. '
             'Joint is the MSE mean of the E285 joint training 61·62·63. Search and Mask are deterministic regressions with 277 updates per condition, and s00 is an identifier. '
             'Development E284 ID ASTEROIDFull evaluation 2026125284, 256 maps. ')
    if passed:setting+='New evaluation 2026125286, 256 maps each for ID and OOD, frozen ASTEROIDFull·DPTFull 42·43·44 each.'
    else:setting+='New map collection and rollout evaluation were not started because the development condition was not met.'
    lines=['# E286 · DarkPoint single-query Attention separated training','',f'**{dec}**','',setting,'',rules,'',
           'The primary metric is goal-coordinate MSE. G=Mask−Search, B=Origin/2−Search, J=Joint−Search, T=Shift−Search, M=Search−Joint. '
           'Larger is better for G·B·J·T, and smaller is better for the undiscovered loss M. Intervals are 95% map resampling on fixed models. '
           'The comparison includes input-axis selection, search cost and regression regularization. The direct policies are the history collectors.']
    entries=[]
    def add(kind,m,t,rows):
        cfg,_=package('E286','Key search','Joint',m,t,rows,K=20,H=75,retained_history=True,eval_seed=ES if passed else coll.ES)
        cfg['job_type']=kind
        cfg['config'].update(comparison_suite='key_search',comparison_variable='fitting_procedure',rules=rules,
            training_budget='69x4+1 ridge fits' if kind=='train' else 'frozen',updates=277 if kind=='train' else 0)
        entries.append((cfg,rows))
    for m in FIT:
        with np.load(fitfile(m)) as z:
            i=int(z['pick'])
            lines+=['',f"[heuristic] Training search {m} candidate {i}, cross-validation MSE {z['cv'][i]:.6f}. Candidate 0 is uniform, and from 1 on they are positive and negative scores in input order."]
            add('train',m+'Fit',0,[{'candidate':k,'train/cv_mse':float(v)} for k,v in enumerate(z['cv'])])
    header=['','|History·condition|Maps 42·43·44|Search|Mask [heuristic]|Joint|Shift [mixed · includes heuristic]|Origin [heuristic]|First [heuristic]|',
            '|---|---|---|---|---|---|---|---|']
    lines+=header
    cells=['# E286 · Per-seed coordinate error','',setting,'',rules]+header
    contrasts=['','|History·condition|G|B|J|T|M|','|---|---|---|---|---|---|']
    fmt=lambda v:'|'.join(f'{x:.6f}' for x in v)+('|—' if len(v)==5 else '')
    for key,block in stats.items():
        for label,a in block.items():
            if 'mse' not in a:
                lines.append(f"|{key} {label}|{a['n']}|[unverified]|—|—|—|—|—|")
                continue
            lines.append(f"|{key} {label}|{a['n']}|{fmt(a['mse'])}|")
            for s,v,n in zip(SEEDS,a['cells'],a['n']):cells.append(f'|{key} {label} s{s}|{n}|{fmt(v)}|')
            items=[]
            for j,v in enumerate(a['diff']):
                ci='[%.6f, %.6f]'%tuple(a['ci'][j]) if a['ci'] else '[unverified]'
                items.append(f'{v:+.6f} {ci}')
            contrasts.append('|'+key+' '+label+'|'+'|'.join(items)+'|')
    for sidx,s in enumerate(SEEDS):
        for j,name in enumerate(NAMES):
            row={}
            for key,block in stats.items():
                for label,a in block.items():
                    if 'mse' in a and j<len(a['mse']):
                        row[key.replace('_','/')+'/'+label+'/goal_mse']=a['cells'][sidx][j]
            add('diagnostic',name,s,[row])
    lines+=contrasts+['','[Per-seed diagnostics](E286/cells.md) · train/cv_mse, diagnostic goal_mse. Fable independent review [unverified].']
    (D/'cells.md').write_text('\n'.join(cells+contrasts)+'\n')
    if passed:
        lines+=['','Applying the same criterion to the new-map auxiliary conditions gives '+str({k:classify(v) for k,v in stats.items() if k!='Dev'})+'.',
                'The rollouts below are the scores of the frozen collection policies. The new goal estimator was not used for control. [All episodes and paired differences](E286/episodes.md)']
        hdr=['','|Split|Seed|Method|Episode|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|']
        table=['# E286 · Frozen collector scores','',setting,'','The fraction of episodes exceeding the per-episode budget; differences are in %p.']+hdr
        lines+=hdr
        for sp,s in itertools.product(SPLITS,(*SEEDS,'mean')):
            v={d:np.mean([curves[sp,d,t] for t in SEEDS if s in (t,'mean')],axis=0) for d in DON}
            v['ASTEROIDFull − DPTFull']=v[DON[0]]-v[DON[1]]
            for d,curve in v.items():
                for k,row in enumerate(curve,1):
                    line=f'|{sp}|{s}|{d}|{k}|{coll.c.numbers(row)}|'
                    table.append(line)
                    if s=='mean' and k==20:lines.append(line)
        (D/'episodes.md').write_text('\n'.join(table)+'\n')
        names=['return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation']
        for d,s in itertools.product(DON,SEEDS):
            rows=[dict(episode=k+1) for k in range(20)]
            for sp in SPLITS:
                for r,v in zip(rows,curves[sp,d,s]):r.update({sp+'/'+k:float(x) for k,x in zip(names,v)})
            add('eval',d,s,rows)
    write(D/'statistics.json',verdict=dec,stats=stats)
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    report('E286',lines,dec,paths,lambda:entries)
    log(dec)

def run():
    guard(True)
    weights=[fit(m) for m in FIT]
    for t in old.TS:
        with np.load(old.fitfile(t,'Full')) as z:weights.append(z['w'].astype(float))
    dev=analyze([diagnostic('Dev',DON[0],s,weights) for s in SEEDS])
    if (D/'screen.json').exists():assert read(D/'screen.json')==dev
    else:write(D/'screen.json',**dev)
    log('Existing map assignment condition '+str(eligible(dev)))
    stats={'Dev':dev}
    curves={}
    paths=basepaths
    if eligible(dev):
        guard(True)
        curves=collect()
        paths=allpaths
        for sp,d in itertools.product(SPLITS,DON):
            stats[sp+'_'+d]=analyze([diagnostic(sp,d,s,weights) for s in SEEDS])
    guard(True)
    assert set(paths)==set((ROOT/'raw').glob('E286-*.npz'))
    if (D/'check.json').exists():
        assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths}
        assert read(D/'statistics.json')['stats']==stats
    else:publish_result(stats,curves,paths)
    guard()
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E286','E286')
    log('publication complete')

if __name__=='__main__':
    guard()
    arg=sys.argv[1]
    if arg=='register':
        assert not list((ROOT/'raw').glob('E286-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif arg=='pipeline':
        assert not os.environ['CUDA_VISIBLE_DEVICES']
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
    elif arg=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    elif int(arg) in SEEDS:worker(int(arg))
    else:raise ValueError(arg)
