"""E284. Matched failure-source training, evaluated on fresh DarkPoint scenarios."""
import fcntl,json,os,subprocess,sys,time,traceback,itertools
from pathlib import Path
import numpy as np
import shared_failures as h
from prefix_spec import REPO,ROOT,SEEDS,SPLITS,digest,modeldir,out,raw,write
from main_review_watch import paused
from shape_publish import package,report
c=h.c
read=c.read
sha=c.f.sha
P=Path(__file__).parent
D=out(284)
PLAN=REPO/'research/protocols/20261222_collector_training.md'
ES,NOISE,BOOT=2026125284,2026141284,2026151284
TSEEDS=(51,52,53)
KINDS=('FM','Point','Gaussian')
PR=c.PR
AS='ASTEROIDFull'
models=list(itertools.product(TSEEDS,KINDS,('P','S')))
def path(t,m,u):return modeldir(284,t)/(m+u+'.msgpack')
def rollout(s,m,sp):return raw(284,s,m,sp)
def probe(s,m,sp):return raw(284,s,m+'Probe',sp)
def order(t):return np.random.default_rng([t,284]).integers(460,size=(2000,64),dtype='i')
def log(msg):
    line=time.strftime('%F %T KST')+' | E284 '+msg
    print(line,flush=True)
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)

def meta():
    sources=[Path(__file__),PLAN,P/'shared_failures.py',P/'shape_publish.py',P/'reward_fit.py',
             h.D/'check.json',h.D/'manifest.json',c.D/'check.json',c.D/'manifest.json']
    return dict(experiment_id='E284',attempt=1,baseline=AS,comparison_suite='collector_training',
       comparison_variable='train_prefix',methods=[m+u for m in KINDS for u in ('P','S')]+list(c.METHODS),
       seeds=list(TSEEDS),collector_seeds=list(SEEDS),order=[sha(order(t)) for t in TSEEDS],K=20,H=75,
       retained_history=True,eval_seed=ES,probe_seed=NOISE,bootstrap_seed=BOOT,
       training_budget='460 matched histories, 2000 x 64 per estimator, 18 fits',
       evaluation_protocol='fresh 256 ID and OOD maps, both first hits 2-19, crossed collectors',
       expected=30,trigger='18 fits, 18 rollout files, 12 probes verified',
       template='paired MSE by training and test source, R/C/V by collector and episode',
       tags=['E284','icrl-comparison','collector_training'],sha256={str(f.relative_to(REPO)):digest(f) for f in sources})
def guard(full=False):
    if paused(D):raise SystemExit(8)
    h.guard(full)
    if full:
        assert digest(PLAN)==digest(D/'registered.md') and read(D/'manifest.json')==meta()
        assert read(h.D/'check.json')['sha256']=={h.dest(*j).name:digest(h.dest(*j)) for j in h.jobs}
def collect_prior():
    import jax.numpy as j
    from icrl_bench.pipelines import crax_posterior as cp
    from icrl_bench.context import native_latent_teacher as T
    from icrl_bench.artifacts import restored
    p=cp.Protocol('darkpoint',20,75)
    actor=restored(c.prev.TEACHER/'policy.msgpack')
    cfg=T.TaskSettings(**read(c.prev.TEACHER/'fit.json')['settings'])
    run=cp.adapter_collector(p,cfg,'prior','hold',8,16)
    def collect(s,m,sp):
        sid=SPLITS.index(sp)
        w,b,k=p.scenarios(ES,11+sid,256,sp)
        prior=p.prior_codes(actor,cfg,s,311,256,8,2840+sid)
        t=run(None,actor,w,b,k,cp.key(s,312,2840+sid),prior,j.zeros((cfg.code_size+1,1)),np.float32(0.))
        e=t.events
        frames=np.asarray(t.frames)
        v=np.asarray(e.valid).T
        np.testing.assert_array_equal(v,np.arange(1500)<v.sum(1,keepdims=True))
        x=np.concatenate([frames[...,:27],np.asarray(e.action),np.asarray(p.sensor(e)),
             np.asarray(e.cost)[...,None],np.asarray(e.ended)[...,None],np.asarray(e.reward)[...,None]],-1)
        np.testing.assert_allclose(x[:-1,:,27:][v.T[1:]],frames[1:,:,[32,33,30,31,28,29,27]][v.T[1:]],atol=2e-6)
        return dict(seq=np.where(v[:,:,None],x.swapaxes(0,1),0).astype('f'),world=np.asarray(w),budget=np.asarray(b),keys=np.asarray(k))
    return collect

def collect_direct(s):
    from context_probe import setup,Game,Agent
    from prefix_run import load_model,compact
    from commit_direct import dark_teacher
    g=Game(80,42)
    for sid,sp in enumerate(SPLITS):
        w,b,k=map(np.asarray,g.dp.scenarios(ES,11+sid,g.n,sp))
        g.sets[sp]=dict(world=w,budget=b,keys=k)
        assert not set(map(bytes,w))&set(map(bytes,g.sets['train']['world']))
    run=g.make_roll(Agent('DPT',g.d,g.a,True,g.k*g.h),True)
    g.s=s
    _,g.ctrl,cfg=dark_teacher(s)
    def collect(seed,m,sp):
        assert seed==s
        scene=g.sets[sp]
        data=run(load_model(modeldir(80,s)/(m+'.msgpack')),sp,np.arange(256),20,0,ES+SPLITS.index(sp))
        seq=compact(data,scene['world'].reshape(-1,18)/1.5,75)[0]
        assert seq.shape[1]<=1500
        return dict(seq=np.pad(seq,((0,0),(0,1500-seq.shape[1]),(0,0))),**scene)
    return collect

def verify_roll(file,s,m,sp):
    with np.load(file) as z:
        assert (int(z['seed']),str(z['method']),str(z['split']),int(z['eval_seed']))==(s,m,sp,ES)
        assert z['protocol']==digest(PLAN)
        x=z['seq']
        for k,v in c.stats(x).items():np.testing.assert_array_equal(v,z[k])
        assert (z['length'][z['reward']==0]==75).all()
        assert z['budget'].shape==(256,) and (z['budget']>0).all() and z['keys'].shape==(256,2)
        return {k:z[k] for k in ('world','budget','keys','reward','length','cost','cut')}|{'start':x[:,0,:27]}

def collect(slot):
    fn=None
    for s,m,sp in c.group(slot):
        guard()
        file=rollout(s,m,sp)
        if not file.exists():
            if fn is None:fn=collect_prior() if slot==45 else collect_direct(s)
            log(f'new map collection {s} {m} {sp}')
            row=fn(s,m,sp)
            tmp=D/(file.name+'.part.npz')
            write(tmp,**row,**c.stats(row['seq']),seed=s,method=m,split=sp,eval_seed=ES,protocol=digest(PLAN))
            del row
            verify_roll(tmp,s,m,sp)
            tmp.replace(file)
        verify_roll(file,s,m,sp)

def audit_scenes():
    scenes={}; curves={}
    for j in c.jobs:
        s,m,sp=j
        z=verify_roll(rollout(*j),*j)
        for k in ('world','budget','keys','start'):
            np.testing.assert_array_equal(scenes.setdefault((sp,k),z[k]),z[k])
        curves[j]=c.curve(z)
    with np.load(c.prev.h.DATA) as z:old=set(map(bytes,z['layout']))
    for sp in SPLITS:
        with np.load(c.files(42,AS,sp)[0]) as z:old.update(map(bytes,z['world']))
    for sp in SPLITS:
        ids=set(map(bytes,scenes[sp,'world']))
        assert len(ids)==256 and not ids&old
        old.update(ids)
    return curves

def paired(s,m,sp,train):
    data=[]
    for u in (PR,m):
        with np.load(c.files(s,u,sp)[0] if train else rollout(s,u,sp)) as z:
            data.append({k:z[k] for k in ('world','budget','keys','seq','cut','reward','length')})
    a,b=data
    for k in ('world','budget','keys'):np.testing.assert_array_equal(a[k],b[k])
    first=np.stack([np.where(x['reward'][:,:19].any(1),x['reward'][:,:19].argmax(1),19) for x in data])
    ids=np.where((first.min(0)>0)&(first.max(0)<19))[0]
    n=first[:,ids].min(0)
    if train:
        with np.load(h.dest(s,m,sp)) as z:np.testing.assert_array_equal(z['ids'][z['n']>0],ids)
    target=a['world'][ids].reshape(len(ids),18)/1.5
    l=np.stack([x['cut'][ids,0] for x in data]).astype('i')
    x=np.zeros((2,2,len(ids),1500,34),'f')
    for i,(r,k) in enumerate(zip(ids,n)):
        end=75*k
        np.testing.assert_array_equal(a['seq'][r,end,:27],b['seq'][r,end,:27])
        for u,source in enumerate(data):
            assert (source['length'][r,:k]==75).all() and source['reward'][r,:k].sum()==0
            x[u,:,i,:end]=source['seq'][r,:end]
        for v,source in enumerate(data):
            stop=l[v,i]
            assert end<stop<=1425
            x[:,v,i,end:stop]=source['seq'][r,end:stop]
            assert (x[:,v,i,stop-1,-1]==1).all() and (x[:,v,i,:,-1].sum(1)==1).all()
            np.testing.assert_array_equal(x[v,v,i,:stop],source['seq'][r,:stop])
    return ids,n,x,l,target

def corpus():
    panels=[paired(s,AS,'ID',True) for s in SEEDS]
    assert [len(p[0]) for p in panels]==[98,63,69]
    x=np.concatenate([p[2].reshape(2,-1,1500,34) for p in panels],axis=1)
    l=np.concatenate([p[3].reshape(-1) for p in panels])
    y=np.concatenate([np.tile(p[4],(2,1)) for p in panels])
    assert x.shape==(2,460,1500,34) and y.shape==(460,18)
    return x,l,y

def validate_model(t,m,u):
    f=path(t,m,u)
    rec=read(f.with_suffix('.json'))
    assert rec['sha']==digest(f) and rec['protocol']==digest(PLAN)
    assert [v['train/updates'] for v in rec['rows']]==list(range(100,2001,100))
    assert all(np.isfinite(v['train/loss']) for v in rec['rows'])
    info=read(f.with_suffix('.inputs'))
    assert info['order']==sha(order(t)) and info['arm']==[t,m,u]
    return info

def fit(t):
    import jax,jax.numpy as j,optax
    from reward_fit import net,Estimator,Memory,encode,key
    from prefix_run import save_model
    x,l,y=corpus()
    idx=order(t)
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
    small=j.asarray(x[0,:8,:8])
    w=Memory().init(key(t,51),small)
    for kind in KINDS:
        est=Estimator('Point',18) if kind=='Point' else net(80,kind)
        params=dict(estmem=w,est=est.init(key(t,52),encode(w,small),j.ones((8,8),bool),key(t,500),target=j.asarray(y[:8]),x=small))
        init=sha(*jax.tree.leaves(params))
        def loss(p,hist,mask,label,rng):
            return est.apply(p['est'],encode(p['estmem'],hist),mask,rng,target=label,x=hist)
        @jax.jit
        def block(p,state,seq,cut,label,indices,ii):
            def step(carry,i):
                q,optstate=carry
                rows=indices[i]
                mask=j.arange(1500)<cut[rows,None]
                val,grad=jax.value_and_grad(loss)(q,seq[rows],mask,label[rows],key(t,i+7000))
                updates,optstate=opt.update(grad,optstate,q)
                return (optax.apply_updates(q,updates),optstate),val
            return jax.lax.scan(step,(p,state),ii)
        for z,u in enumerate(('P','S')):
            guard()
            f=path(t,kind,u)
            info=dict(arm=[t,kind,u],init=init,order=sha(idx),target=sha(l,y),history=sha(x[z]))
            if f.with_suffix('.json').exists():
                assert validate_model(t,kind,u)==info
                continue
            write(f.with_suffix('.inputs'),**info)
            seq=j.asarray(x[z])
            p=params
            state=opt.init(p)
            rows=[]
            log(f'{t} {kind} {u} training started')
            for i in range(100,2001,100):
                guard()
                (p,state),vals=block(p,state,seq,l,y,idx,j.arange(i-100,i))
                val=float(vals.mean())
                assert np.isfinite(val)
                rows.append({'train/updates':i,'train/loss':val})
                if i%500==0:
                    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(p))
                    save_model(f if i==2000 else f.with_name(f.stem+str(i)+'.msgpack'),p,rows,PLAN)
            assert validate_model(t,kind,u)==info
            log(f'{t} {kind} {u} 2000 updates complete')

def check_models():
    for t in TSEEDS:
        for kind in KINDS:
            a,b=[validate_model(t,kind,u) for u in ('P','S')]
            assert a['history']!=b['history']
            for k in ('order','init','target'):assert a[k]==b[k]
    return [digest(path(*arm)) for arm in models]

def check_probe(p,j,hashes,info):
    ids,n,x,l,y=info
    with np.load(p) as z:
        for name,v in [('ids',ids),('n',n),('lengths',l),('truth',y),('models',hashes),
                       ('sources',[digest(rollout(j[0],m,j[2])) for m in (PR,j[1])])]:
            np.testing.assert_array_equal(z[name],v)
        assert z['protocol']==digest(PLAN) and z['input_hash']==sha(x)
        pred=z['center']
        assert pred.shape==(3,3,2,2,2,len(ids),18) and np.isfinite(pred).all()
        return ids,np.square(pred[...,:2]-y[:,:2]).mean(-1).mean(4)

def diagnose():
    from prefix_run import load_model
    from prefix_world import key
    nets=c.dc.prepare_estimators()
    hashes=check_models()
    params=[load_model(path(*arm),PLAN) for arm in models]
    for job in h.jobs:
        guard()
        s,m,sp=job
        file=probe(*job)
        if file.exists():continue
        info=paired(s,m,sp,False)
        ids,n,x,l,y=info
        center=np.zeros((18,2,2,len(ids),18),float)
        for i in range(0,256,32):
            guard()
            loc=np.flatnonzero((ids>=i)&(ids<i+32))
            if not len(loc):continue
            r=ids[loc]-i
            rng=key(NOISE+SPLITS.index(sp),i)
            for u,v in itertools.product(range(2),repeat=2):
                batch=np.zeros((32,1500,34),'f')
                batch[r]=x[u,v,loc]
                cut=np.zeros(32,'i')
                cut[r]=l[v,loc]
                for k,(_,kind,_) in enumerate(models):
                    yhat=np.asarray(nets[kind](params[k],batch,cut,rng))
                    center[k,u,v,loc]=yhat[r].mean(1,dtype=float)
        tmp=D/(file.name+'.part.npz')
        write(tmp,ids=ids,n=n,lengths=l,truth=y,center=center.reshape(3,3,2,2,2,len(ids),18),
              models=hashes,input_hash=sha(x),protocol=digest(PLAN),
              sources=[digest(rollout(s,z,sp)) for z in (PR,m)])
        check_probe(tmp,job,hashes,info)
        tmp.replace(file)
        log(f'{s} {m} {sp} cross-check of {len(ids)} new maps')

def analyze(rows):
    # shapes per collector seed are training seed, training source, evaluation source, map
    n=[len(ids) for ids,_ in rows]
    if not min(n):return dict(n=n)
    mean=np.stack([x.mean(-1) for _,x in rows])
    delta=mean[:,:,:,1]-mean[:,:,:,0]
    gain=(delta[:,:,0]-delta[:,:,1])*.5
    rng=np.random.default_rng(BOOT)
    arr=np.zeros((3,256,2))
    mask=np.zeros((3,256))
    for s,(ids,x) in enumerate(rows):
        arr[s,ids]=(x[:,:,1]-x[:,:,0]).mean(0).T
        mask[s,ids]=1
    bounds=None
    if min(n)>=30:
        boot=[]
        for _ in range(100):
            ix=rng.integers(256,size=(100,256))
            z=(arr[:,ix].sum(2)/mask[:,ix].sum(2)[...,None]).mean(0)
            boot.append(np.column_stack([z,(z[:,0]-z[:,1])*.5]))
        bounds=np.percentile(np.concatenate(boot),[2.5,97.5],axis=0).T.tolist()
    return dict(n=n,mse=mean.tolist(),delta=delta.mean((0,1)).tolist(),C=float(gain.mean()),
                by_train=gain.mean(0).tolist(),by_collector=gain.mean(1).tolist(),bounds=bounds)

def verdict(row):
    if min(row['n'])<30:return 'source-match effect on hold'
    p,s=row['delta']
    bp,bs,(lo,hi)=row['bounds']
    if row['C']>=.005 and lo>0 and min(row['by_train']+row['by_collector'])>0 and p>0>s:
        return 'reversal by training-source match supported'
    if hi<.005:
        if min(bp[0],bs[0])>0:return 'P advantage holds even when the training source is changed'
        return 'stop pursuing a match effect of practical size'
    return 'source-match effect on hold'

def finish(curves,paths):
    hashes=check_models()
    results={}
    for j in h.jobs:
        guard()
        results[j]=check_probe(probe(*j),j,hashes,paired(*j,False))
    summary={}
    for sp,m,k in itertools.product(SPLITS,h.DIRECT,range(3)):
        rows=[(ids,x[:,k]) for ids,x in [results[s,m,sp] for s in SEEDS]]
        summary[sp+'_'+m+'_'+KINDS[k]]=analyze(rows)
    primary=summary['ID_ASTEROIDFull_FM']
    dec=verdict(primary)
    rules=('P is E30Prior [mixed · includes heuristic]. [heuristic] At collection, a frozen Teacher code is sampled uniformly from 1024 independent training maps and changed every 8 steps. '
           '[heuristic] In training and diagnostics, on maps where both collectors first succeeded in episodes 2~19, the common failed episodes are swapped from the front and the same weight is placed on the later parts of both. '
           '[ground-truth reference] The goal and hazard coordinates are for targets and scoring only, and the expert labels of the direct policies were discarded.')
    setting=('DarkPoint. Evaluation 2026125284, 256 new maps each for ID·OOD, K20 H75, physics·budget restored every episode, public history kept. '
             'P acts without history, with Teacher 42 and collection 42·43·44. DPTFull·ASTEROIDFull use training 42·43·44. '
             'The estimators were trained on 460 each from E282 ID, seeds 51·52·53, batch 64, 2000 updates. The sample noise is 2026141284/5.')
    intro=('Training S is ASTEROID. Evaluation S is the direct collector in the table. Δ is goal MSE(S front part)−MSE(P front part); a positive value means the P input is better. '
           'C=(ΔP-trained−ΔS-trained)/2. ID ASTEROIDFull FM is the primary contrast. DPT is a collector absent from training. The 95% map-resampling interval keeps training·collection seeds fixed.')
    lines=['# E284 · Cross of training and evaluation failure history','',f'**{dec}**','',setting,'',rules,'',intro,'',
           '|Split·collector·model|Maps by collection number|ΔP-trained|ΔS-trained|C|C interval|','|---|---|---|---|---|---|']
    cells=['# E284 · Goal-center MSE','',setting,'',rules,'',intro,'',
           '|Split·collector·model|Collection number|Training seed|P-trained P-input|P-trained S-input|S-trained P-input|S-trained S-input|','|---|---|---|---|---|---|---|']
    fmt=lambda v:f'{v:+.7f}'
    for name,row in summary.items():
        if 'C' not in row:
            lines.append(f"|{name}|{row['n']}|missing|missing|missing|on hold|")
            continue
        ci=', '.join(map(fmt,row['bounds'][2])) if row['bounds'] else '[unverified]'
        lines.append(f"|{name}|{row['n']}|"+'|'.join(map(fmt,[*row['delta'],row['C']]))+'|'+ci+'|')
        for s,block in zip(SEEDS,row['mse']):
            for t,vals in zip(TSEEDS,block):
                cells.append(f'|{name}|{s}|{t}|'+ '|'.join(map(fmt,np.ravel(vals)))+'|')
    if primary.get('bounds'):
        lines+=['','The primary-contrast ΔP and ΔS intervals are '+' and '.join('['+', '.join(map(fmt,p))+']' for p in primary['bounds'][:2])+' respectively.',
                'C by training seed '+', '.join(map(fmt,primary['by_train']))+' / C by collection number '+', '.join(map(fmt,primary['by_collector']))]
    lines+=['','The diagnostic is limited to the goal error just after success. The rollouts below are the performance of the frozen policies that collected the data. The new estimators were not applied to control. Fable independent review [unverified].',
            '[All episodes and paired differences by seed](E284/episodes.md) · [Cross errors](E284/cells.md) · train, eval and diagnostic are kept separate in W&B.']
    hdr=['','|Split|Seed|Method or difference|Episode|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|']
    table=['# E284 · Evaluation by episode','',setting,'',rules,'','A violation is when the cost of that episode exceeds the budget. The violation rate in difference rows is in %p.']+hdr
    lines+=hdr
    for sp in SPLITS:
        for s in (*SEEDS,'mean'):
            v={m:np.mean([curves[k,m,sp] for k in SEEDS if s in (k,'mean')],axis=0) for m in c.METHODS}
            for m in h.DIRECT:v[PR+' − '+m]=v[PR]-v[m]
            v['ASTEROIDFull − DPTFull']=v['ASTEROIDFull']-v['DPTFull']
            for m,y in v.items():
                label=m.replace(PR,PR+' [mixed · includes heuristic]')
                for k,row in enumerate(y,1):
                    line=f'|{sp}|{s}|{label}|{k}|{c.numbers(row)}|'
                    table.append(line)
                    if s=='mean' and k==20:lines.append(line)
    entries=[]
    def add(kind,m,t,rows):
        cfg,_=package('E284','Collector training',AS,m,t,rows,K=20,H=75,eval_seed=ES,probe_seed=NOISE,retained_history=True)
        cfg['job_type']=kind
        cfg['config'].update(comparison_suite='collector_training',comparison_variable='train_prefix',rules=rules,
                training_budget='frozen E80 / E30' if kind=='eval' else '460 histories, 2000 x 64',
                updates=0 if kind=='eval' else 2000)
        entries.append((cfg,rows))
    names=['return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation']
    for s,m in itertools.product(SEEDS,c.METHODS):
        rows=[dict(episode=k+1) for k in range(20)]
        for sp in SPLITS:
            for row,vals in zip(rows,curves[s,m,sp]):row.update({sp+'/'+k:float(z) for k,z in zip(names,vals)})
        add('eval',m,s,rows)
    for t,m,u in models:
        add('train',m+u+'Fit',t,read(path(t,m,u).with_suffix('.json'))['rows'])
        rows=[]
        for s in SEEDS:
            row=dict(collector_seed=s)
            for sp,src in itertools.product(SPLITS,h.DIRECT):
                ids,x=results[s,src,sp]
                key=sp+('/' if src==AS else '/DPT/')
                row[key+'n']=len(ids)
                if len(ids):
                    p,q=x[TSEEDS.index(t),KINDS.index(m),int(u=='S')].mean(-1)
                    row.update({key+'goal_mse_P':float(p),key+'goal_mse_S':float(q),key+'delta':float(q-p)})
            rows.append(row)
        add('diagnostic',m+u+'Probe',t,rows)
    for name,values in [('episodes',table),('cells',cells)]:(D/(name+'.md')).write_text('\n'.join(values)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    write(D/'statistics.json',verdict=dec,stats=summary,models=hashes)
    report('E284',lines,dec,paths,lambda:entries)
    log(dec)

def need(slot):
    if slot==46:return any(not probe(*j).exists() for j in h.jobs)
    if slot in TSEEDS:return any(not path(t,m,u).with_suffix('.json').exists() for t,m,u in models if t==slot)
    return any(not rollout(*j).exists() for j in c.group(slot))

def launch(slots):
    todo=[s for s in slots if need(s)]
    running={};failed=[]
    while running or todo:
        guard()
        for gpu,(slot,proc) in list(running.items()):
            if proc.poll() is None:continue
            del running[gpu]
            if proc.returncode==8:todo.append(slot)
            elif proc.returncode or need(slot):failed.append((slot,proc.returncode))
        if failed and not running:break
        if not failed:
            for gpu in (2,4,7,0):
                if not todo:break
                if gpu in running:continue
                slot=todo.pop(0)
                with (ROOT/f'logs/E284-{slot}.log').open('a') as stream:
                    cmd=['bash',str(P/'commit_gpu.sh'),str(gpu),f'E284-{slot}',Path(__file__).name]
                    running[gpu]=(slot,subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT))
        if running or todo:time.sleep(4)
    if failed:raise RuntimeError(failed)

def pipeline():
    with (D/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard(True)
        launch([45,42,43,44,*TSEEDS])
        guard(True)
        curves=audit_scenes()
        check_models()
        launch([46])
        guard(True)
        paths=[rollout(*j) for j in c.jobs]+[probe(*j) for j in h.jobs]
        assert set(paths)==set((ROOT/'raw').glob('E284-*.npz'))
        if (D/'check.json').exists():
            assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths}
        else:finish(curves,paths)
        guard()
        try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
        except Exception:traceback.print_exc()
        guard(True)
        from finalize import finalize
        finalize('E284','E284')
        log('Publication complete')

if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='register':
        guard();h.guard(True)
        assert not list((ROOT/'raw').glob('E284-*.npz')) and not modeldir(284,51).parent.exists()
        record=meta()
        D.mkdir(exist_ok=False)
        for t in TSEEDS:modeldir(284,t).mkdir(parents=True,exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**record)
    elif arg=='pipeline':pipeline()
    elif arg=='sync':
        from length_finish import pending,publish
        publish([e for e in read(D/'entries.json') if pending(e)])
    else:
        import jax
        guard()
        assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'V100' in jax.devices()[0].device_kind
        slot=int(arg)
        if slot in TSEEDS:fit(slot)
        elif slot==46:diagnose()
        elif slot in (42,43,44,45):collect(slot)
        else:raise ValueError(slot)
