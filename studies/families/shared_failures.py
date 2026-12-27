"""E283. Exchange only complete failed episodes preceding both first successes."""
import fcntl,json,os,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import collector_pair as c
from prefix_spec import REPO,ROOT,SEEDS,SPLITS,digest,out,raw,write
from main_review_watch import paused
from shape_publish import package,report

D=out(283)
P=Path(__file__).parent
PLAN=REPO/'research/protocols/20261222_shared_failures.md'
BOOT=2026151283
read=c.read
DIRECT=c.dc.DON
jobs=[(s,m,sp) for s in SEEDS for sp in SPLITS for m in DIRECT]
def dest(s,m,sp):return raw(283,s,m,sp)
def log(msg):
    line=time.strftime('%F %T KST')+' | E283 '+msg
    print(line,flush=True)
    with (ROOT.parent/'RESEARCH.log').open('a') as file:print(line,file=file)

def meta():
    sources=[PLAN,Path(__file__),P/'collector_pair.py',P/'shape_publish.py',REPO/'src/icrl_bench/envs/crax/dark_env.py']
    sources.extend(c.D/x for x in ('manifest.json','check.json','statistics.json'))
    return dict(experiment_id='E283',attempt=1,comparison_suite='shared_failures',comparison_variable='failure_source',
       baseline='ASTEROIDFull',methods=list(DIRECT),donor=c.PR,seeds=list(SEEDS),eval_seed=c.ES,probe_seed=c.NOISE,
       bootstrap_seed=BOOT,K=20,H=75,retained_history=True,training_budget='frozen E279, no updates',
       evaluation_protocol='E282 common hits by k19, matched failed prefix crossover',expected=12,
       template='original_D failure_F remainder T interaction goal_mse',trigger='12 checked arrays and E282 equality',
       tags=['icrl-comparison','E283','shared_failures','diagnostic'],sha256={str(p.relative_to(REPO)):digest(p) for p in sources})

def guard(full=False):
    if paused(D):raise SystemExit(8)
    c.guard(full)
    if full:
        assert digest(PLAN)==digest(D/'registered.md') and read(D/'manifest.json')==meta()
        assert read(c.D/'check.json')['sha256']=={p.name:digest(p) for j in c.jobs for p in c.files(*j)}

def load(s,m,sp):
    src,probe=c.files(s,m,sp)
    with np.load(src) as z,np.load(probe) as b:
        assert b['source']==digest(src)
        np.testing.assert_array_equal(b['cells'],c.prev.CELLS)
        np.testing.assert_array_equal(z['cut'],b['cut'])
        hit=z['reward'][:,:19]>0
        assert np.all(z['length'][z['reward']==0]==75)
        return dict(x=z['seq'],l=z['cut'][:,0].astype('i'),first=hit.argmax(1),
             world=z['world'],budget=z['budget'],keys=z['keys'],center=b['center'][:,:,0])

def panel(s,m,sp):
    a,b=load(s,c.PR,sp),load(s,m,sp)
    for k in ('world','budget','keys'):np.testing.assert_array_equal(a[k],b[k])
    ids=np.flatnonzero((a['l']>0)&(b['l']>0))
    n=np.minimum(a['first'][ids],b['first'][ids])
    offset=n*75
    orig=[]
    for u in a,b:
        x=u['x'];l=u['l'][ids]
        assert np.all((l>offset)&(l<=1425))
        np.testing.assert_array_equal(x[ids,l-1,-1],1)
        np.testing.assert_array_equal(x[ids,l-1,-2],1)
        np.testing.assert_array_equal(x[ids,l-1,26],x[ids,75*u['first'][ids],26])
        np.testing.assert_allclose(x[ids,offset,:26],x[ids,0,:26],rtol=0,atol=2e-6)
        for i,k in zip(ids,n):
            v=x[i,:75*k].reshape(k,75,34)
            assert not v[:,:,-1].any() and not v[:,:74,-2].any() and v[:,74,-2].all()
            np.testing.assert_allclose(v[:,0,26],np.arange(k)/20,rtol=0,atol=1e-6)
            assert x[i,:u['l'][i],-1].sum()==1
        orig.append(u['center'][:,ids])
    np.testing.assert_allclose(a['x'][ids,offset,:27],b['x'][ids,offset,:27],rtol=0,atol=2e-6)
    return a,b,dict(ids=ids,n=n,truth=a['world'][ids,0]/1.5,original=np.stack(orig),lengths=np.stack([a['l'][ids],b['l'][ids]]))

def predict(a,b,info,sp,net,models):
    from prefix_world import key
    ids,n=info['ids'],info['n']
    center=np.empty_like(info['original'])
    delta=0.
    # Original branch order is PP, SS. Exchanged branch order is SP, PS.
    for side,(u,v) in enumerate(((a,b),(b,a))):
        for i in range(0,256,32):
            guard()
            loc=np.flatnonzero((ids>=i)&(ids<i+32))
            if not len(loc):continue
            rows=ids[loc]-i
            sl=slice(i,i+32)
            l=u['l'][sl]
            x=np.where(np.arange(1500)[None,:,None]<l[:,None,None],u['x'][sl],0)
            y=x.copy()
            for j,r in zip(loc,rows):
                t=n[j]*75
                y[r,:t]=v['x'][i+r,:t]
                assert np.array_equal(x[r,t:],y[r,t:]) and y[r,:,-1].sum()==1
            rng=key(c.NOISE+SPLITS.index(sp),i)
            for k,model in enumerate(models):
                def run(z):return np.asarray(net(model,z,l,rng))[rows].mean(1,dtype=float)
                orig=run(x)
                new=run(y)
                delta=max(delta,float(np.max(abs(orig-info['original'][side,k,loc]))))
                assert delta<=.0002
                same=n[loc]==0
                np.testing.assert_array_equal(new[same],orig[same])
                new[same]=info['original'][side,k,loc[same]]
                center[side,k,loc]=new
    return center,delta

def validate(file,j,info):
    s,m,sp=j
    with np.load(file) as z:
        for name,x in info.items():np.testing.assert_array_equal(z[name],x)
        assert z['protocol']==digest(PLAN) and (int(z['seed']),str(z['method']),str(z['split']))==j
        assert 0<=z['delta']<=.0002
        swapped=z['swapped']
        orig=info['original']
        assert swapped.shape==orig.shape==(2,27,len(info['ids']),18)
        assert np.isfinite(swapped).all() and np.isfinite(orig).all()
        mask=info['n']==0
        np.testing.assert_array_equal(swapped[:,:,mask],orig[:,:,mask])
        four=np.stack((orig[0],swapped[0],swapped[1],orig[1]))
        mse=np.square(four[...,:2]-info['truth']).mean(-1)
        w=np.asarray(read(c.D/'manifest.json')['choices']).mean(0)
        pp,s_p,p_s,ss=np.einsum('i,bij->bj',w,mse)
        d=pp-ss
        f=((pp-s_p)+(p_s-ss))/2
        rem=((pp-p_s)+(s_p-ss))/2
        np.testing.assert_allclose(d,f+rem,rtol=0,atol=1.e-12)
        np.testing.assert_array_equal(f[mask],0.)
        ref=read(c.D/'statistics.json')['contrasts'][sp+'_'+m+'_0']
        assert len(d)==ref['n'][SEEDS.index(s)] and abs(d.mean()-ref['seeds'][SEEDS.index(s)])<=1.e-9
        return dict(ids=info['ids'],active=int((~mask).sum()),delta=float(z['delta']),
           scores=np.stack([d,f,rem,f-d/2,pp-s_p,p_s-ss,pp-s_p-p_s+ss],1),goal=mse.mean((1,2)))

def worker():
    import jax
    from prefix_run import load_model
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'V100' in jax.devices()[0].device_kind
    net=c.dc.prepare_estimators()['FM']
    models=[load_model(c.f.model(k),c.f.PLAN) for k in c.prev.CELLS]
    for j in jobs:
        guard()
        path=dest(*j)
        if path.exists():continue
        a,b,info=panel(*j)
        s,m,sp=j
        y,delta=predict(a,b,info,sp,net,models)
        tmp=D/(path.name+'.part.npz')
        write(tmp,**info,swapped=y,delta=delta,protocol=digest(PLAN),seed=s,method=m,split=sp)
        validate(tmp,j,info)
        tmp.replace(path)
        log(f'{s} {m} {sp} source and swap verification complete, max source-center difference {delta:.3g}')
        del a,b

def bootstrap(cases):
    x=np.zeros((3,256,4))
    mask=np.zeros((3,256))
    for k,row in enumerate(cases):
        x[k,row['ids']]=row['scores'][:,:4]
        mask[k,row['ids']]=1
    rng=np.random.default_rng(BOOT)
    boot=[]
    for _ in range(100):
        ix=rng.integers(256,size=(100,256))
        boot.append((x[:,ix].sum(2)/mask[:,ix].sum(2)[...,None]).mean(0))
    return np.percentile(np.concatenate(boot),[2.5,97.5],axis=0).T

def verdict(bounds,values):
    if bounds[0]>0 and min(values)>0 and min((sum(values)-values)/2)>0:return 'primary contribution of common failure history supported'
    if bounds[1]<0:return 'common-failure-history-centered explanation stopped'
    return 'common failure history contribution on hold'

def finish():
    results={}
    for j in jobs:
        guard()
        a,b,info=panel(*j)
        results[j]=validate(dest(*j),j,info)
        del a,b
    desc=('DarkPoint offline diagnostic. Evaluation 2026123124 of E282, 256 maps each for ID·OOD, K20 H75, physics and budget restored every episode, public history retained. '
          'S is DPTFull or ASTEROIDFull (training 42·43·44), P is E30Prior [mixed · includes heuristic] (frozen Teacher 42, collection 42·43·44). '
          '27 frozen FM, 32 samples, noise 2026141282/3. No new runs or training.')
    rules=('[heuristic] During collection P sampled uniformly from 1024 independent map codes and updated every 8 steps. '
           '[heuristic] In the diagnostic, as many failed episodes as both sides share before their first success were swapped from the start. '
           '[heuristic] In the diagnostic the FM with the lower overall (A) or goal (G) training velocity loss was selected and ties were averaged uniformly. '
           '[ground-truth reference] Actual coordinates are for scoring only. The expert labels of the direct-policy collection were discarded.')
    formula=('The first letter is the front part, the second the back part. R is the A−G goal-center MSE. D=R(PP)−R(SS), '
             'F=((R(PP)−R(SP))+(R(PS)−R(SS)))/2, T=F−D/2. The 256 maps were resampled 10,000 times in common across collection numbers. '
             'Intervals are 95% percentile intervals with collector and model fixed. Maps without a swap are included with F=0.')
    lines=['# E283 · Contribution of failure history before the first success','',desc,'',rules,'',formula,'',
        '|Split|Direct collector|Common successes|Swappable count|D|F [95% interval]|Remainder|T [95% interval]|','|---|---|---|---|---|---|---|---|']
    table=['# E283 · Per-seed goal-center error and rank difference','',desc,'',rules,'',formula,'',
           'The effects with P and S fixed in the back part are FP and FS respectively. The interaction is FP−FS. PP·SP·PS·SS are each the goal MSE averaged over 27 models.','',
           '|Split|S|Seed|Common|Swappable|D|F|Remainder|T|FP|FS|Interaction|PP|SP|PS|SS|','|---|'+'---|'*15]
    stats={}
    entries=[]
    names=['original_D','failure_F','remainder','T','FP','FS','interaction']
    fmt=lambda x:f'{x:+.7f}'
    for m in DIRECT:
        for sp in SPLITS:
            z=[results[s,m,sp] for s in SEEDS]
            means=np.stack([row['scores'].mean(0) for row in z])
            ci=bootstrap(z)
            avg=means.mean(0)
            n=[len(row['ids']) for row in z]
            act=[row['active'] for row in z]
            stats[sp+'_'+m]=dict(mean=avg.tolist(),bounds=ci.tolist(),seeds=means.tolist(),n=n,active=act,
                  omit_F=((means[:,1].sum()-means[:,1])/2).tolist())
            if sp=='ID' and m=='ASTEROIDFull':dec=verdict(ci[3],means[:,1])
            interval=lambda k:fmt(avg[k])+' ['+', '.join(map(fmt,ci[k]))+']'
            lines.append(f'|{sp}|{m}|{n}|{act}|{fmt(avg[0])}|{interval(1)}|{fmt(avg[2])}|{interval(3)}|')
            for s,values,row in zip(SEEDS,means,z):
                table.append(f"|{sp}|{m}|{s}|{len(row['ids'])}|{row['active']}|"+'|'.join(map(fmt,[*values,*row['goal']]))+'|')
        for s in SEEDS:
            rows=[dict(condition=k) for k in range(4)]
            for sp in SPLITS:
                z=results[s,m,sp]
                rows[0].update({sp+'/'+key:float(v) for key,v in zip(names,z['scores'].mean(0))})
                for k,r in enumerate(rows):r[sp+'/goal_mse']=float(z['goal'][k])
            cfg,_=package('E283','Shared failures','ASTEROIDFull',m,s,rows,K=20,H=75,eval_seed=c.ES,
                          retained_history=True,probe_seed=c.NOISE,order=['PP','SP','PS','SS'])
            cfg['config'].update(comparison_suite='shared_failures',comparison_variable='failure_source',rules=rules)
            entries.append((cfg,rows))
    prim=stats['ID_ASTEROIDFull']
    maxerr=max(row['delta'] for row in results.values())
    lines+=['','The primary contrast is ID ASTEROIDFull. F with collection numbers 42·43·44 left out one at a time is '+', '.join(map(fmt,prim['omit_F']))+'. '
             'Max reproduction difference of source sample centers '+f'{maxerr:.3g}'+'.','',
             'Failures that continued longer than the earlier-succeeding of the two collectors, and success timing and success path, all go into the remainder. '
             'The swapped histories were built from fixed action sequences. Whether the actual policy would choose the same actions after the swap is [unverified]. '
             'Policy outcome and safety improvement are not judged. Fable design review [unverified] because the limit was exceeded.','',
             '[Per-seed contrasts and goal MSE](E283/cells.md) · The W&B condition order is PP, SP, PS, SS.']
    (D/'cells.md').write_text('\n'.join(table)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    write(D/'statistics.json',verdict=dec,stats=stats,maxerr=maxerr)
    report('E283',lines,dec,[dest(*j) for j in jobs],lambda:entries)
    log(dec)

def pipeline():
    with (D/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard(True)
        paths=[dest(*j) for j in jobs]
        while not all(p.exists() for p in paths):
            guard()
            with (ROOT/'logs/E283-worker.log').open('a') as outlog:
                for gpu in (2,4,7,0):
                    guard()
                    ret=subprocess.run(['bash',str(P/'commit_gpu.sh'),str(gpu),'E283-1',Path(__file__).name],
                                       stdout=outlog,stderr=subprocess.STDOUT).returncode
                    if ret==0:break
                    if ret!=8:raise RuntimeError(('worker',gpu,ret))
                else:time.sleep(20)
        guard(True)
        assert set(paths)==set((ROOT/'raw').glob('E283-*.npz'))
        if (D/'check.json').exists():
            assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths}
        else:finish()
        guard()
        try:subprocess.run([sys.executable,__file__,'sync'],timeout=180,check=True)
        except Exception:traceback.print_exc()
        guard(True)
        from finalize import finalize
        finalize('E283','E283')
        log('publication complete')

if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='register':
        guard();c.guard(True)
        assert not list((ROOT/'raw').glob('E283-*.npz'))
        record=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**record)
    elif arg=='pipeline':pipeline()
    elif arg=='sync':
        from length_finish import pending,publish
        publish([e for e in read(D/'entries.json') if pending(e)])
    elif arg=='1':worker()
    else:raise ValueError(arg)
