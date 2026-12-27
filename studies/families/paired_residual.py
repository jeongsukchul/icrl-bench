"""E290. Frozen offline replay. No environment step or training."""
import os,sys,json,time,fcntl,itertools,subprocess,traceback
from pathlib import Path
import numpy as np
from prefix_spec import REPO,ROOT,SEEDS,SPLITS,raw,out,modeldir,write,digest
from e49_specs import teacher
from main_review_watch import paused
from shape_publish import report,package
P=Path(__file__).resolve().parent
D=out(290)
PLAN=REPO/'research/protocols/20261222_paired_residual.md'
DON=('ASTEROIDFull','DPTFull')
EST=('FM','Gaussian','GMM4')
BASE=(*DON,'Truth','Wrong','Point')
NAMES=(*BASE,*(m+a for m in EST for a in ('Center','Own','Pair')))
ACT=(*BASE,*(m+a for m in EST for a in ('Center','Own1','Pair1','Own2','Pair2')))
PAIR=2026154290
def pairing(sp):
    ix=np.random.default_rng(PAIR+SPLITS.index(sp)).permutation(256).reshape(128,2)
    mate=np.empty(256,int)
    mate[ix]=ix[:,::-1]
    assert (mate!=np.arange(256)).all() and np.array_equal(mate[mate],np.arange(256))
    return ix,mate
def indices(sp):
    _,mate=pairing(sp)
    i=np.arange(256)
    return np.stack((i,256+np.minimum(i,mate),512+np.maximum(i,mate))).astype('uint32')
JOBS=list(itertools.product(SEEDS,SPLITS,DON))
ES,NOISE,BOOT=2026125284,2026152290,2026153290
read=lambda f:json.loads(f.read_text())
dst=lambda s,sp,d:raw(290,s,d,sp)
def log(msg):
    line=time.strftime('%F %T KST | E290 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def meta():
    files=[Path(__file__),PLAN,out(287)/'check.json',REPO/'src/icrl_bench/context/native_latent_teacher.py']
    files.extend(P/(n+'.py') for n in ('prefix_model','prefix_run','reward_fit','prefix_world','control_run','shape_publish','e49_specs'))
    files.extend([out(284)/'check.json',P/'channel_memory.py',REPO/'src/icrl_bench/rl/networks.py'])
    expected=read(out(284)/'check.json')['sha256']
    files.extend(raw(287,t,DON[0]+"Read","Dev") for t in SEEDS)
    ref=read(out(287)/'check.json')['sha256']
    fit=raw(287,0,'Zero','fit')
    assert ref[fit.name]==digest(fit)
    files.append(fit)
    old=set()
    for sp in SPLITS:
        f=raw(287,42,DON[0],sp)
        assert ref[f.name]==digest(f)
        with np.load(f) as a:old.update(map(bytes,a['world']))
        files.append(f)
    for s,sp,d in JOBS:
        f=raw(284,s,d,sp)
        assert digest(f)==expected[f.name]
        with np.load(f) as a:assert old.isdisjoint(map(bytes,a['world']))
        files.append(f)
    for s in SEEDS:
        for i,names in [(80,(*DON,'FitPointFull')),(123,tuple('DarkPoint'+m for m in EST)),(92,('Adapt',))]:
            for m in names:
                f=modeldir(i,s)/(m+'.msgpack')
                assert digest(f)==read(f.with_suffix('.json'))['sha']
                files.extend([f,f.with_suffix('.json')])
        ck=teacher(s)/'policy.msgpack'
        assert digest(ck)==read(ck.parent/'fit.json')['sha256']
        files.extend([ck,ck.parent/'fit.json'])
    return dict(experiment_id='E290',comparison_suite='paired_residual',comparison_variable='history_noise',
       seeds=list(SEEDS),baseline='FMOwn',attempt=1,methods=list(NAMES),donors=list(DON),
       training_budget='frozen E80 E92 E123 E287, no updates',eval_seed=ES,noise_seed=NOISE,pair_seed=PAIR,bootstrap_seed=BOOT,
       K=20,H=75,retained_history=True,trials_per_split=256,tags=['icrl-comparison','E290','paired_residual'],
       evaluation_protocol='offline E284 all valid queries in episode 20, fixed codes through episode 19',
       primary='OOD ASTEROIDFull teacher action MSE, H/G/R',expected=12,trigger='12 verified arrays',
       template='MSE per donor split seed, paired contrasts, local W&B',sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==meta() and digest(PLAN)==digest(D/'registered.md')
def data(s,sp,d):
    from channel_memory import features
    f=raw(284,s,d,sp)
    with np.load(f) as a,np.load(raw(287,0,'Zero','fit')) as b:
        assert a['eval_seed']==ES and a['seed']==s and a['method']==d and a['split']==sp
        x=a['seq'];world=a['world'].reshape(256,18)/np.float32(1.5)
        n=a['length'][:,:19].sum(1).astype('i')
        live=np.arange(75)<a['length'][:,19,None]
        last=x[np.arange(256)[:,None],n[:,None]+np.arange(75)]
        assert live[:,0].all() and (last[~live]==0).all()
        np.testing.assert_allclose(last[live][:,26],.95,atol=1e-6)
        fields=np.stack([features(v[:l].astype(float),'Zero') for v,l in zip(x,n)])
        goal=((fields-b['xm'])/b['scale']@b['b']+b['ym']).astype('f')
        if sp=='ID' and d==DON[0]:
            with np.load(raw(287,s,d+'Read','Dev')) as dev:np.testing.assert_allclose(goal,dev['pred'][0],atol=1e-6)
        return x,n,live,last,world,goal
def backend():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    import jax,jax.numpy as j
    from prefix_model import Estimator,Policy,encode
    from prefix_run import load_model
    from prefix_world import key
    from reward_fit import net,model
    from control_run import Controller,features,params
    from icrl_bench.context import native_latent_teacher as T
    from icrl_bench.artifacts import restored
    assert jax.default_backend()=='cpu'
    def pre(est):
        @jax.jit
        def run(p,x,n,keys):
            mask=j.arange(1500)<n[:,None]
            mem=encode(p['estmem'],j.where(mask[:,:,None],x,0.))
            def one(a,b,k):
                eps=jax.random.normal(k,(1,32,18))
                return est.apply(p['est'],a[None],b[None],k,32,noise=eps)[0,:,2:]
            return jax.vmap(one)(mem,mask,keys)
        return run
    draws={m:pre(net(80,m) if m!='Point' else Estimator('Point',18)) for m in (*EST,'Point')}
    @jax.jit
    def direct(p,x,n,q):
        mem=encode(p['polmem'],x)
        def predict(t,y):
            return Policy(2,True).apply(p['policy'],mem,j.arange(1500)<(n+t)[:,None],y,j.zeros((len(x),0,18)))
        return jax.vmap(predict,in_axes=(0,1),out_axes=1)(j.arange(75),q)
    @jax.jit
    def control(p,q,g,h):
        def predict(y,z):
            a=j.broadcast_to(y[:,None],(len(y),z.shape[1],27)).reshape(-1,27)
            code=j.concatenate([j.broadcast_to(g[:,None],(*z.shape[:2],2)),z],-1)
            act=Controller(80).apply(p,features(80,a,code.reshape(-1,18)))
            return act.reshape(len(y),-1,2).mean(1)
        return jax.vmap(predict,in_axes=(1,None),out_axes=1)(q,h)
    def compute(s,sp,d,a):
        x,n,live,last,world,g=a
        q=last[:,:,:27]
        cp=restored(teacher(s)/'policy.msgpack')
        cfg=T.TaskSettings(**read(teacher(s)/'fit.json')['settings'])
        z=T.encode_context(cp,j.asarray(world),cfg)
        label=np.asarray(j.tanh(T.action_from_code(cp,j.asarray(q[:,:,:26].reshape(-1,26)),j.repeat(z,75,axis=0),cfg)[0])).reshape(256,75,2)
        actor=params(92,s,'Adapt')
        def batches(fn):
            return np.concatenate([np.asarray(fn(slice(i,i+32))) for i in range(0,256,32)])
        def apply(h):
            return batches(lambda ix:control(actor,q[ix],g[ix],h[ix]))
        y={}
        for m in DON:
            par=load_model(modeldir(80,s)/(m+'.msgpack'))
            y[m]=batches(lambda ix:direct(par,x[ix],n[ix],q[ix]))
        hz=world[:,None,2:]
        y['Truth']=apply(hz)
        _,mate=pairing(sp)
        y['Wrong']=apply(hz[mate])
        keys=jax.vmap(jax.vmap(lambda i:key(NOISE+SPLITS.index(sp),i)))(j.asarray(indices(sp)))
        for bank in (1,2):np.testing.assert_array_equal(keys[bank],keys[bank,mate])
        saved={}
        for m in ('Point',*EST):
            guard()
            par=load_model(modeldir(80,s)/'FitPointFull.msgpack') if m=='Point' else model(80,s,m)
            def sample(b):
                return batches(lambda ix:draws[m](par,x[ix],n[ix],keys[b,ix]))
            if m=='Point':
                saved[m]=sample(0)
                y[m]=apply(saved[m])
                continue
            h=np.stack([sample(b) for b in range(3)])
            saved[m]=h
            center=h[0].mean(1,keepdims=True)
            y[m+'Center']=apply(center)
            for b in (1,2):
                res=h[b]-h[b].mean(1,keepdims=True)
                for name,dx in (('Own',res),('Pair',res[mate])):
                    v=center+dx
                    np.testing.assert_allclose(v.mean(1),center[:,0],atol=2e-6)
                    y[m+name+str(b)]=apply(v)
        return dict(**saved,target=label*live[:,:,None],actions=np.stack([y[m] for m in ACT])*live[:,:,None],
                    methods=ACT,seed=s,split=sp,donor=d,valid=live,goal=g,protocol=digest(PLAN),mate=mate,keys=np.asarray(keys))
    return compute
def check(r,a,s,sp,d):
    x,n,k,last,w,g=a
    assert r['seed']==s and r['donor']==d and r['split']==sp and r['protocol']==digest(PLAN)
    np.testing.assert_array_equal(r['methods'],ACT)
    np.testing.assert_array_equal(r['mate'],pairing(sp)[1])
    for b in (1,2):np.testing.assert_array_equal(r['keys'][b],r['keys'][b,r['mate']])
    np.testing.assert_array_equal(r['valid'],k)
    np.testing.assert_array_equal(r['goal'],g)
    for m in (*EST,'Point'):
        assert r[m].shape==((256,1,16) if m=='Point' else (3,256,32,16)) and np.isfinite(r[m]).all()
    y,t=r['actions'],r['target']
    assert y.shape==(len(ACT),256,75,2) and t.shape==(256,75,2)
    assert np.max(abs(y))<=1.00001 and np.max(abs(t))<=1.00001 and (y[:,~k]==0).all() and (t[~k]==0).all()
    err=np.max(abs(y[ACT.index(d)]-last[:,:,27:29]))
    assert err<=.002,(s,sp,d,err)
    pred=dict(zip(ACT,y.astype(float)))
    def mse(u,v):return np.square(u-v).sum((1,2))/(2*k.sum(1))
    by={m:mse(y,t) for m,y in pred.items()}
    for m in EST:
        for name in ('Own','Pair'):
            by[m+name]=(by[m+name+'1']+by[m+name+'2'])/2
        by[m+'Dhistory']=sum(mse(pred[m+'Own'+b],pred[m+'Pair'+b]) for b in ('1','2'))/2
        by[m+'Dnoise']=sum(mse(pred[m+name+'1'],pred[m+name+'2']) for name in ('Own','Pair'))/2
    return by,float(err)
def summarize(by,sp):
    contrasts={'H':by['Wrong']-by['Truth']}
    for m in EST:
        contrasts[m+'G']=by[m+'Center']-by[m+'Own']
        for b in ('','1','2'):contrasts[m+'R'+b]=by[m+'Pair'+b]-by[m+'Own'+b]
        for key in ('Dhistory','Dnoise'):contrasts[m+key]=by[m+key]
    for d in (*DON,'Point'):
        for m in NAMES:
            if d!=m:contrasts[d+'-'+m]=by[d]-by[m]
    mat=np.stack(list(contrasts.values()))
    draws=np.random.default_rng(BOOT).integers(128,size=(10000,128))
    counts=np.zeros((len(draws),128),np.float64)
    np.add.at(counts,(np.arange(len(draws))[:,None],draws),1/128)
    paired=mat.mean(1)[:,pairing(sp)[0]].mean(2)
    lb,ub=np.percentile(counts@paired.T,[2.5,97.5],axis=0)
    return {k:dict(delta=float(a.mean()),lo=float(l),hi=float(u),seeds=a.mean(1).tolist()) for k,a,l,u in zip(contrasts,mat,lb,ub)}
def verdict(stats):
    b=stats['OOD_ASTEROIDFull']
    cond={'H':.0025,'FMG':.0025,'FMR':.0005}
    if b['H']['hi']<cond['H']:return 'hazard-information usage margin not met'
    if any(b[k]['hi']<cond[k] for k in ('FMG','FMR')):return 'expansion of per-history hazard deviation stopped'
    if min(b['FMR1']['delta'],b['FMR2']['delta'])>0 and all(b[k]['delta']>=v and b[k]['lo']>0 for k,v in cond.items()) and all(
        min(*b[k]['seeds'],stats['ID_ASTEROIDFull'][k]['delta'],stats['OOD_DPTFull'][k]['delta'])>0 for k in ('FMG','FMR')):
        return 'same-noise history effect candidate'
    return 'same-noise history effect on hold'
def label(m):
    if m in DON:return m
    return m+' [mixed · includes heuristic]'+(' [ground-truth reference]' if m in ('Truth','Wrong') else '')
def publish_result(data,err):
    desc=PLAN.read_text().split('## Frozen data and contrasts')[1].split('## Verdict')[0]
    stats={};rows={};jobs=[]
    for sp,d in itertools.product(SPLITS,DON):
        k=sp+'_'+d
        by={name:np.stack([data[s,sp,d][name] for s in SEEDS]) for name in data[42,sp,d]}
        stats[k]=summarize(by,sp)
        rows[k]=np.stack([by[m].mean(1) for m in NAMES],1)
    dec=verdict(stats)
    lines=['# E290 · DarkPoint history effect of hazard deviation and sample noise','',dec,'',
           'Offline diagnostic. The measured value is the per-map mean squared error against the 20-episode expert actions. No policy was newly rolled out. Fable independent review [unverified].',
           'Maximum absolute error of collection-action reconstruction %.7f.'%err,desc,
           'H is Wrong−Truth, G is Center−Own, R is Pair−Own. Positive values favor the true hazard and the own history, respectively. Own and Pair are the mean error over the two noise draws. R1·R2 are R for the individual noise draws. Dhistory and Dnoise are the MSE between actions that differ only in history and only in noise, respectively. The primary contrasts are H of OOD ASTEROIDFull and FM G·R. Intervals are 95% intervals resampling the 128 map pairs with the models fixed.',
           '[All collectors·seeds·paired contrasts](E290/cells.md) · [raw-data hashes](E290/check.json) · split/collector/action_mse under diagnostic.',
           '', '|Collection history|Contrast|Mean|95% interval|42·43·44|','|---|---|---|---|---|']
    long=lines[:8]+['','|History|Method|Mean MSE|42·43·44|','|---|---|---|---|']
    show=lambda v:' / '.join(f'{x:.7f}' for x in v)
    for k,v in rows.items():
        for m,col in zip(NAMES,v.T):long.append(f'|{k}|{label(m)}|{col.mean():.7f}|{show(col)}|')
    long+=['',*lines[-2:]]
    for k,v in stats.items():
        for m,c in v.items():
            name=m if '-' not in m else ' − '.join(map(label,m.split('-')))
            line=f"|{k}|{name}|{c['delta']:+.7f}|[{c['lo']:+.7f}, {c['hi']:+.7f}]|{show(c['seeds'])}|"
            long.append(line)
            if '-' not in m:lines.append(line)
    lines+=['','|Method|'+'|'.join(rows)+'|','|---|---|---|---|---|']
    for i,m in enumerate(NAMES):
        lines.append('|'+label(m)+'|'+'|'.join(f'{v[:,i].mean():.7f}' for v in rows.values())+'|')
        for j,s in enumerate(SEEDS):
            r=[{k.replace('_','/')+'/action_mse':float(v[j,i]) for k,v in rows.items()}]
            if m.endswith('Own'):
                for k,vals in stats.items():
                    for metric in ('R','G','Dhistory','Dnoise'):
                        r[0][k.replace('_','/')+'/'+metric]=vals[m[:-3]+metric]['seeds'][j]
            metadata,r=package('E290','DarkPoint paired residual','FMOwn',m,s,r,eval_seed=ES,K=20,H=75,
                history='full through 19, fixed episode 20 queries',trials_per_split=256,intervention=label(m),rules=desc)
            metadata['config'].update(comparison_suite='paired_residual',comparison_variable='history_noise')
            jobs.append((metadata,r))
    (D/'cells.md').write_text('\n'.join(long)+'\n')
    write(D/'statistics.json',verdict=dec,stats=stats,mse={k:v.tolist() for k,v in rows.items()},max_error=err)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E290',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
    log(dec)
def run():
    guard(True)
    compute=None;loss={};maxerr=0.;maps={}
    for arg in JOBS:
        guard()
        s,sp,d=arg
        a=data(*arg)
        np.testing.assert_array_equal(maps.setdefault(sp,a[4]),a[4])
        f=dst(*arg)
        if not f.exists():
            if compute is None:compute=backend()
            r=compute(*arg,a)
            check(r,a,*arg)
            write(f,**r)
        with np.load(f) as r:loss[arg],err=check(r,a,*arg)
        maxerr=max(maxerr,err)
        log(f'{s} {sp} {d} verified, maximum collection-action error {err:.7f}')
    assert len(set(map(bytes,np.concatenate(list(maps.values())))))==512
    assert set((ROOT/'raw').glob('E290-*.npz'))==set(dst(*j) for j in JOBS)
    guard(True)
    if not (D/'check.json').exists():publish_result(loss,maxerr)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E290','E290')
    log('publishing complete')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E290-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
