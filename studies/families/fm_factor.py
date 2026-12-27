"""E279. Factorial intervention on three sources of DarkPoint FM randomness."""
import fcntl,hashlib,itertools,json,os,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import training_hit as h
from prefix_spec import REPO,ROOT,SEEDS,digest,modeldir,out,raw,write
from main_review_watch import paused
from shape_publish import package,report
D=out(279)
PLAN=REPO/'research/protocols/20261222_fm_factor.md'
P=Path(__file__).parent
read=h.read
diag=[(s,s,s) for s in SEEDS]
dev=list(itertools.product((42,44),repeat=3))
new=list(itertools.product((45,46,47),repeat=3))
extra=[c for c in dev if c not in diag]
def method(c):return f'FMQ{c[1]}N{c[2]}'
def file(c):return raw(279,c[0],method(c),'paired')
def model(c):return modeldir(279,c[0])/(method(c)+'.msgpack')
def log(s):
    line=time.strftime('%F %T KST')+' | E279 '+s
    print(line,flush=True)
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)

def meta():
    files=[Path(__file__),PLAN,P/'training_hit.py',P/'device.sh',P/'commit_gpu.sh',P/'env.sh',
           out(278)/'check.json',out(278)/'manifest.json']
    hashes=h.meta()['sha256']
    for s in SEEDS:
        path=raw(278,s,'Train','paired')
        assert digest(path)==read(out(278)/'check.json')['sha256'][path.name]
        files.append(path)
    hashes.update({str(f.relative_to(REPO)):digest(f) for f in files})
    return dict(experiment_id='E279',attempt=1,comparison_suite='fm_factor',comparison_variable='initialization_query_noise',
        baseline='E123 FM diagonal',reference='E278 Gaussian',methods=sorted(set(map(method,diag+dev+new))),
        seeds=list(range(42,48)),eval_seed=h.ES,gate=[list(c) for c in diag],conditional=[list(c) for c in extra+new],
        training_budget='2000 updates x 64 per cell, at most 36 cells',evaluation_protocol='E278 paired first hit before/after, 32 draws',
        K=20,H=75,retained_history=True,tasks=648,eligible=580,tags=['icrl-comparison','E279','fm_factor'],
        template='paired MSE and variance shares',trigger='3 or 36 validated checkpoints and arrays per diagonal rule',sha256=hashes)

def guard(full=False):
    if paused(D) or paused(h.ARCH.parents[1]):raise SystemExit(8)
    record=read(D/'manifest.json')
    assert digest(PLAN)==digest(D/'registered.md')==record['sha256'][str(PLAN.relative_to(REPO))]
    assert digest(Path(__file__))==record['sha256'][str(Path(__file__).relative_to(REPO))]
    if full:
        h.guard(True)
        assert record==meta()

def inputs():
    x,a=h.data()
    for s in SEEDS:
        with np.load(raw(278,s,'Train','paired')) as f:
            for k,v in a.items():np.testing.assert_array_equal(v,f[k])
    return x,a
def sha(*arr):
    obj=hashlib.sha256()
    for x in arr:obj.update(np.ascontiguousarray(x))
    return obj.hexdigest()
def replay(q,a):
    r,t=h.sampling(q,a['end'])
    if q in SEEDS:
        with np.load(raw(278,q,'Train','paired')) as f:
            np.testing.assert_array_equal(r,f['row'])
            np.testing.assert_array_equal(t,f['query'])
    return sha(r,t)

def fit(c,data,sampled):
    import jax,jax.numpy as j,optax
    from reward_fit import Memory,encode,net,sample,key
    from prefix_run import load_model,save_model
    I,Q,N=c
    path=model(c)
    x0,mask,_,target,_=sample(data,key(I,500),8)
    w=Memory().init(key(I,51),x0)
    v=encode(w,x0)
    est=net(80,'FM')
    init=est.init(key(I,52),v,mask,key(I,500),target=target,x=x0)['params']
    common={k:z for k,z in init.items() if k!='out'}
    shared=sha(*jax.tree.leaves((w,common)))
    if I in SEEDS:assert shared==read(modeldir(123,I)/'DarkPointFM.input.json')['shared_init']
    record=dict(cell=list(c),shared=shared,init=sha(*jax.tree.leaves((w,init))),sampled=sampled)
    if path.with_suffix('.json').exists():
        assert read(path.with_suffix('.inputs'))==record
        return load_model(path,PLAN)
    write(path.with_suffix('.inputs'),**record)
    p=dict(estmem=w,est={'params':init})
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
    state=opt.init(p)
    def loss(p,b,rng):
        x,mask,_,target,_=b
        return est.apply(p['est'],encode(p['estmem'],x),mask,rng,target=target,x=x)
    @jax.jit
    def block(p,state,data,indices):
        def step(carry,i):
            p,state=carry
            b=sample(data,key(Q,i+300),1500,j.int32(len(data[0])))
            val,grad=jax.value_and_grad(loss)(p,b,key(N,i+7000))
            updates,state=opt.update(grad,state,p)
            return (optax.apply_updates(p,updates),state),val
        return jax.lax.scan(step,(p,state),indices)
    rows=[]
    start=time.monotonic()
    for i in range(100,2001,100):
        guard()
        (p,state),vals=block(p,state,data,j.arange(i-100,i))
        value=float(vals.mean())
        assert np.isfinite(value)
        rows.append({'train/updates':i,'train/loss':value,'train/seconds':time.monotonic()-start})
        if i%500==0:print(c,rows[-1],flush=True)
    assert all(np.isfinite(np.asarray(u)).all() for u in jax.tree.leaves(p))
    save_model(path,p,rows,PLAN)
    return p

def predict(x,a,f,p):
    from prefix_world import key
    ix=a['eligible']
    result=np.empty((len(ix),2,32,2),np.float32)
    for i in range(0,len(ix),32):
        guard()
        j=ix[np.minimum(i+np.arange(32),len(ix)-1)]
        n=min(32,len(ix)-i)
        for phase in (0,1):
            l=(a['first'][j]-1+phase).astype('i')
            visible=np.arange(1500)<l[:,None]
            b=np.where(visible[:,:,None],x[j],0)
            assert not b[~visible].any() and np.all(b[:,:,-1].sum(1)==phase)
            result[i:i+n,phase]=np.asarray(f(p,b,l,key(h.ES,i)))[:n,:,:2]
    return result

def validate(c,a,path):
    m=model(c)
    rec=read(m.with_suffix('.json'))
    inputs=read(m.with_suffix('.inputs'))
    assert inputs['cell']==list(c) and rec['protocol']==digest(PLAN) and rec['sha']==digest(m)
    assert [z['train/updates'] for z in rec['rows']]==list(range(100,2001,100))
    assert all(np.isfinite(z['train/loss']) for z in rec['rows'])
    with np.load(path) as d:
        expected=dict(**inputs,goal=a['goal'],eligible=a['eligible'],first=a['first'],model=rec['sha'],protocol=digest(PLAN),eval_seed=h.ES)
        for k,v in expected.items():np.testing.assert_array_equal(d[k],v)
        z=d['draws']
    assert z.shape==(580,2,32,2) and np.isfinite(z).all()
    return np.square(z.mean(2,dtype=float)-a['goal'][:,None,:]).mean((0,2))

def assigned(stage,slot):
    if stage=='gate':return [diag[slot]]
    assert stage=='cross' and read(D/'gate.json')['expand']
    return extra[slot::3]+[c for c in new if sum(c)%3==slot]

def worker(stage,slot):
    guard()
    import jax
    from reward_audit import data
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'V100' in jax.devices()[0].device_kind
    x,a=inputs()
    packed=data(80,42)
    np.testing.assert_array_equal(x,packed[0])
    data=jax.device_put(packed)
    f=h.prev.prepare_estimators()['FM']
    sampling={}
    for c in assigned(stage,slot):
        guard()
        dest=file(c)
        if not dest.exists():
            if c[1] not in sampling:sampling[c[1]]=replay(c[1],a)
            p=fit(c,data,sampling[c[1]])
            draws=predict(x,a,f,p)
            tmp=D/(dest.name+'.part.npz')
            write(tmp,**read(model(c).with_suffix('.inputs')),goal=a['goal'],eligible=a['eligible'],
                  first=a['first'],model=digest(model(c)),protocol=digest(PLAN),eval_seed=h.ES,draws=draws)
            validate(c,a,tmp)
            tmp.replace(dest)
        print(c,validate(c,a,dest),flush=True)

def launch(stage):
    slots={s for s in range(3) if any(not file(c).exists() for c in assigned(stage,s))}
    running={}
    failed=[]
    while slots or running:
        guard()
        for gpu,(slot,proc) in list(running.items()):
            code=proc.poll()
            if code is None:continue
            del running[gpu]
            if code==8:slots.add(slot)
            elif code:failed.append((gpu,slot,code))
        if not failed:
            for gpu in (2,4,7):
                if not slots:break
                if gpu in running:continue
                slot=min(slots);slots.remove(slot)
                with (ROOT/f'logs/E279-{stage}-{slot}.log').open('a') as logfile:
                    cmd=['bash',str(P/'commit_gpu.sh'),str(gpu),f'E279-{100+slot}',Path(__file__).name,stage,str(slot)]
                    running[gpu]=(slot,subprocess.Popen(cmd,stdout=logfile,stderr=subprocess.STDOUT))
        elif not running:raise RuntimeError(failed)
        if slots or running:time.sleep(3)
    if failed:raise RuntimeError(failed)

def gate(a):
    original=[];gaussian=[]
    for s in SEEDS:
        with np.load(raw(278,s,'Train','paired')) as f:
            z=f['draws'].mean(3,dtype=float)
            err=np.square(z-a['goal'][:,None,None,:]).mean((0,3))
            original.append(err[:,1]);gaussian.append(err[:,0])
    pred=np.stack([validate(c,a,file(c)) for c in diag])
    diff=pred[2]-pred[:2].mean(0)
    expand=bool(pred[2,1]>max(pred[:2,1]) and diff[1]>=.02 and diff[1]>diff[0] and np.max(abs(pred[:,1]-np.array(original)[:,1]))<=.02)
    return dict(expand=expand,original=np.array(original).tolist(),gaussian=np.array(gaussian).tolist(),
                replay=pred.tolist(),difference=diff.tolist())

def factors(y):
    a=np.asarray(y,float)
    v=float(a.var())
    means=[a.mean(tuple(j for j in range(3) if j!=k)) for k in range(3)]
    shares=[float(m.var()/v) if v else None for m in means]
    resid=1-sum(shares) if v else None
    return dict(means=[m.tolist() for m in means],variance=v,shares=shares,residual=resid,
                ranges=[float(np.ptp(m)) for m in means],spread=float(np.ptp(a)))

def decide(A,B):
    if B['spread']<.02:return 'reproduction of the large cell difference on new seeds on hold'
    for k,label in enumerate(('initialization','history query sampling','flow time·noise')):
        if all((m['shares'][k] or 0)>.5 and m['ranges'][k]>=.02 for m in (A,B)):return label+' to be checked first'
    if all((m['residual'] or 0)>.5 for m in (A,B)):return 'interaction to be checked first'
    return 'single-factor separation on hold'

def fraction(v):return f'{100*v:.2f}%' if v is not None else 'undefined'

def finish(a,g):
    cells=diag+(extra+new if g['expand'] else [])
    assert set((ROOT/'raw').glob('E279-*.npz'))==set(map(file,cells))
    init={};samples={};values={};entries=[]
    table=['# E279 · FM goal-center error before and after the first success','','I initialization, Q history query, N flow time·noise. Lower is more accurate.','','|I|Q|N|Just before|Just after|After−before|','|---|---|---|---|---|---|']
    for c in cells:
        before,after=values[c]=validate(c,a,file(c))
        i,q,n=c
        m=model(c)
        rec=read(m.with_suffix('.inputs'))
        assert init.setdefault(i,rec['init'])==rec['init']
        assert samples.setdefault(q,rec['sampled'])==rec['sampled']
        table.append(f'|{i}|{q}|{n}|{before:.7f}|{after:.7f}|{after-before:+.7f}|')
        for typ in ('diagnostic','train'):
            rows=read(m.with_suffix('.json'))['rows'] if typ=='train' else [
                {'train_prefix/phase':j,'train_prefix/goal_mse':float(z)} for j,z in enumerate((before,after))]
            cfg,_=package('E279','FM factor','E123 FM diagonal',method(c)+('Train' if typ=='train' else ''),i,rows,
                K=20,H=75,eval_seed=h.ES,query_seed=q,noise_seed=n,retained_history=True,eligible=580)
            cfg['job_type']=typ
            cfg['config'].update(comparison_suite='fm_factor',comparison_variable='initialization_query_noise',
                                 updates=2000,training_budget='E30 train, batch 64 x 2000')
            entries.append((cfg,rows))
    assert len(set(init.values()))==len(set(samples.values()))==(6 if g['expand'] else 3)
    lines=['# E279 · Separating the training randomness of DarkPoint FM','','Offline estimator diagnostic. [All combinations](E279/cells.md) · [Verification](E279/check.json) · [Registration](E279/registered.md)',
        '', 'Of the 648 E30 training maps, the 580 with queries remaining after the first success, K20 H75, history kept across episodes. Evaluation key 2026141278. [ground-truth reference] Per-coordinate mean squared error between goal xy/1.5 and the center of 32 samples. Additional rules of the original collection [unverified]. DPT·ASTEROID are direct-action policies and were excluded from the estimator contrast. No rollout evaluation.',
        '', '|Seed|E278 Gaussian just after|E278 FM just after|Retrained FM just before|Retrained FM just after|After−before|','|---|---|---|---|---|---|']
    for k,s in enumerate(SEEDS):
        b,z=g['replay'][k]
        lines.append(f"|{s}|{g['gaussian'][k][1]:.6f}|{g['original'][k][1]:.6f}|{b:.6f}|{z:.6f}|{z-b:+.6f}|")
    decision='original-seed reproduction on hold'
    stats={}
    if g['expand']:
        lines+=['','Main-effect shares and marginal means. The difference is development 44−42, and max−min for new random numbers.','',
                '|Combination|Factor|Just-after mean per level|Difference|Variance share|','|---|---|---|---|---|']
        for label,cs,size in [('42·44',dev,2),('45·46·47',new,3)]:
            cube=np.array([values[c] for c in cs]).reshape(size,size,size,2)
            b,z=cube[...,0],cube[...,1]
            stats[label]=dict(before=factors(b),after=factors(z),change=factors(z-b))
            u=stats[label]['after']
            for j,name in enumerate(('initialization','query sampling','flow time·noise')):
                av=u['means'][j]
                diff=av[1]-av[0] if size==2 else u['ranges'][j]
                lines.append(f'|{label}|{name}|'+', '.join(f'{v:.6f}' for v in av)+f"|{diff:+.6f}|{fraction(u['shares'][j])}|")
            lines.append(f"|{label}|Interaction total|Range over all cells {u['spread']:.6f}|—|{fraction(u['residual'])}|")
        decision=decide(*(v['after'] for v in stats.values()))
        lines+=['','The two cross tables are deterministic decompositions on the same training maps. The residual may also contain numerical variation. Generalization to new maps and tasks, population significance and rollout improvement are not judged.']
    else:lines+=['','The additional 33 combinations were not run because the original-seed reproduction criterion was not met.']
    lines+=['','In W&B, check train with train/updates and train/loss, and diagnostic with train_prefix/phase and train_prefix/goal_mse.']
    (D/'cells.md').write_text('\n'.join(table)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    write(D/'statistics.json',gate=g,stats=stats,verdict=decision)
    report('E279',lines,decision,list(map(file,cells)),lambda:entries)
    log(decision)

def pipeline():
    with (D/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard(True)
        _,a=inputs()
        launch('gate')
        g=gate(a)
        if (D/'gate.json').exists():assert g==read(D/'gate.json')
        else:
            write(D/'gate.json',**g)
            log(f"original-seed reproduction verdict expand={g['expand']} before/after difference {g['difference']}")
        if g['expand']:launch('cross')
        guard(True)
        assert g==gate(a)
        if not (D/'check.json').exists():finish(a,g)
        else:
            for c in diag+(extra+new if g['expand'] else []):
                validate(c,a,file(c))
                assert digest(file(c))==read(D/'check.json')['sha256'][file(c).name]
        guard()
        try:subprocess.run([sys.executable,__file__,'sync'],timeout=240,check=True)
        except Exception:traceback.print_exc()
        guard(True)
        from finalize import finalize
        finalize('E279','E279')
        log('publication complete')

if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='register':
        h.guard(True)
        assert not paused(D) and not list((ROOT/'raw').glob('E279-*.npz'))
        metadata=meta()
        D.mkdir(exist_ok=False)
        for s in metadata['seeds']:modeldir(279,s).mkdir(parents=True,exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**metadata)
    elif arg=='sync':
        from length_finish import publish,pending
        publish([e for e in read(D/'entries.json') if pending(e)])
    elif arg=='pipeline':pipeline()
    elif arg in ('100','101','102') and int(arg)==100+int(sys.argv[3]):worker(sys.argv[2],int(sys.argv[3]))
    else:raise ValueError(arg)
