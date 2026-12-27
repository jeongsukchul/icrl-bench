"""E282. Replay E124 and collect E30-style roll-ins on its identical scenarios."""
import fcntl,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import archive_transfer as prev
from prefix_spec import REPO,ROOT,SEEDS,SPLITS,digest,modeldir,out,raw,write
from main_review_watch import paused
from shape_publish import package,report

dc=prev.old.cc.prev
f=prev.f
read=prev.read
D=out(282)
P=Path(__file__).parent
PLAN=REPO/'research/protocols/20261222_collector_pair.md'
ES,NOISE,BOOT=2026123124,2026141282,2026151282
PR='E30Prior'
METHODS=(*dc.DON,PR)
jobs=[(s,m,sp) for s in SEEDS for sp in SPLITS for m in METHODS]

def log(msg):
    line=time.strftime('%F %T KST')+' | E282 '+msg
    print(line,flush=True)
    with (ROOT.parent/'RESEARCH.log').open('a') as stream:print(line,file=stream)

def files(s,m,sp):
    return raw(282,s,m,sp),raw(282,s,m+'Probe',sp)

def meta():
    paths=[PLAN,Path(__file__),prev.D/'manifest.json',prev.D/'check.json',prev.D/'replay.json',
           prev.TEACHER/'policy.msgpack',prev.TEACHER/'fit.json']
    paths.extend(P/k for k in ('context_collect.py','context_probe.py','prefix_world.py','prefix_run.py',
        'prefix_model.py','commit_direct.py','archive_transfer.py','darkpoint_center.py','env.sh',
        'device.sh','commit_gpu.sh','shape_publish.py'))
    paths.extend(dc.cached(s,sp,m) for s,m,sp in jobs if m!=PR)
    paths.extend(modeldir(80,s)/(m+'.msgpack') for m in dc.DON for s in SEEDS)
    return dict(experiment_id='E282',attempt=1,baseline='ASTEROIDFull',methods=list(METHODS),
        comparison_suite='collector_pair',comparison_variable='collector',seeds=list(SEEDS),
        teacher_seed=42,eval_seed=ES,bootstrap_seed=BOOT,probe_seed=NOISE,K=20,H=75,retained_history=True,
        choices=read(prev.D/'manifest.json')['choices'],models=[list(c) for c in prev.CELLS],
        training_budget='frozen E80, E30 and E279, zero updates',evaluation_protocol='256 ID and OOD, matched hits and k19',
        tags=['icrl-comparison','E282','collector_pair'],expected=36,trigger='all 36 arrays verified',
        template='paired MSE, R/C/V by episode, split and seed',sha256={str(t.relative_to(REPO)):digest(t) for t in paths})

def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:
        prev.guard(True)
        np.testing.assert_array_equal(prev.frozen()[0],read(prev.D/'manifest.json')['choices'])
        assert digest(PLAN)==digest(D/'registered.md') and read(D/'manifest.json')==meta()

def stats(x):
    assert x.shape==(256,1500,34) and np.isfinite(x).all()
    end=x[:,:,-2]
    assert np.isin(end,[0,1]).all() and (end.sum(1)==20).all()
    right=np.nonzero(end)[1].reshape(256,20)+1
    length=np.diff(right,prepend=0,axis=1)
    assert (length>0).all() and (length<=75).all()
    i,j=np.where(np.arange(1500)<right[:,-1:])
    assert np.count_nonzero(x[np.arange(1500)>=right[:,-1:]])==0
    ep=np.repeat(np.tile(np.arange(20),256),length.ravel())
    np.testing.assert_allclose(x[i,j,26],ep/20,atol=1e-6)
    np.testing.assert_allclose(x[i,j,25],(j-(right-length)[i,ep])/75,atol=1e-6)
    r,c=np.zeros((2,256,20))
    np.add.at(r,(i,ep),x[i,j,-1])
    np.add.at(c,(i,ep),x[i,j,-3])
    assert np.isin(r,[0,1]).all() and (x[:,:,-3]>=0).all()
    assert (x[:,:,-1]<=end).all()
    first=np.where(r[:,:19].any(1),x[:,:,-1].argmax(1)+1,0)
    return dict(length=length,reward=r,cost=c,cut=np.stack([first,right[:,18]],1))

def collect_prior():
    import jax.numpy as j
    from icrl_bench.pipelines import crax_posterior as cp
    from icrl_bench.context import native_latent_teacher as T
    from icrl_bench.artifacts import restored
    p=cp.Protocol('darkpoint',20,75)
    actor=restored(prev.TEACHER/'policy.msgpack')
    cfg=T.TaskSettings(**read(prev.TEACHER/'fit.json')['settings'])
    run=cp.adapter_collector(p,cfg,'prior','hold',8,16)
    def collect(s,m,sp):
        sid=SPLITS.index(sp)
        w,b,k=p.scenarios(ES,11+sid,256,sp)
        prior=p.prior_codes(actor,cfg,s,311,256,8,2820+sid)
        t=run(None,actor,w,b,k,cp.key(s,312,2820+sid),prior,j.zeros((cfg.code_size+1,1)),np.float32(0.))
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
    setup(g)
    run=g.make_roll(Agent('DPT',g.d,g.a,True,g.k*g.h),True)
    g.s=s
    _,g.ctrl,cfg=dark_teacher(s)
    def collect(seed,m,sp):
        assert seed==s
        scene=g.sets[sp]
        data=run(load_model(modeldir(80,s)/(m+'.msgpack')),sp,np.arange(256),20,0,ES+SPLITS.index(sp))
        seq=compact(data,scene['world'].reshape(-1,18)/1.5,75)[0]
        return dict(seq=seq,**scene)
    return collect

def validate(file,s,m,sp):
    with np.load(file) as a:
        assert (int(a['seed']),str(a['method']),str(a['split']),str(a['protocol']))==(s,m,sp,digest(PLAN))
        x=a['seq']
        for k,r in stats(x).items():np.testing.assert_array_equal(r,a[k])
        assert a['budget'].shape==(256,) and (a['budget']>0).all() and a['keys'].shape==(256,2)
        with np.load(dc.cached(s,sp,dc.DON[0] if m==PR else m)) as z:
            np.testing.assert_array_equal(a['world'],z['worlds'])
            if m!=PR:
                for k in ('reward','length'):np.testing.assert_array_equal(a[k],z[k])
                np.testing.assert_array_equal(x[z['index']],z['seq'])
                assert hashlib.sha256(x.tobytes()).hexdigest()==z['prefix_hash'].item()
        return {k:a[k] for k in ('cut','world','keys','budget','reward','length','cost')}|{'start':x[:,0,:27]}

def infer(path,cut,sp,net,params):
    from prefix_world import key
    with np.load(path) as a:x=a['seq']
    y=np.empty((27,256,2,18))
    for t in range(2):
        for i in range(0,256,32):
            guard()
            l=cut[i:i+32,t].astype('i')
            masked=np.where(np.arange(1500)[None,:,None]<l[:,None,None],x[i:i+32],0)
            if t==0:np.testing.assert_array_equal(masked[:,:,-1].sum(1),l>0)
            rng=key(NOISE+SPLITS.index(sp),i)
            for n,p in enumerate(params):
                y[n,i:i+32,t]=np.asarray(net(p,masked,l,rng)).mean(1,dtype=float)
    assert np.isfinite(y).all()
    y[:,cut[:,0]==0,0]=np.nan
    return y

def validate_probe(file,source,a):
    with np.load(file) as b:
        assert str(b['source'])==digest(source) and str(b['protocol'])==digest(PLAN)
        np.testing.assert_array_equal(b['cells'],prev.CELLS)
        np.testing.assert_array_equal(b['cut'],a['cut'])
        y=b['center']
        assert y.shape==(27,256,2,18)
        assert np.isfinite(y[:,:,1]).all() and np.isfinite(y[:,a['cut'][:,0]>0,0]).all()
        assert np.isnan(y[:,a['cut'][:,0]==0,0]).all()
        return y

def group(slot):
    return [(s,m,sp) for s,m,sp in jobs if (45 if m==PR else s)==slot]

def worker(slot):
    import jax
    from prefix_run import load_model
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'V100' in jax.devices()[0].device_kind
    guard()
    collect=None
    net=dc.prepare_estimators()['FM']
    params=[load_model(f.model(c),f.PLAN) for c in prev.CELLS]
    for s,m,sp in group(slot):
        guard()
        log(f'{s} {m} {sp} check and collection of missing parts started')
        path,probe=files(s,m,sp)
        if not path.exists():
            assert not probe.exists()
            if collect is None:collect=collect_prior() if slot==45 else collect_direct(s)
            data=collect(s,m,sp)
            tmp=D/(path.name+'.part.npz')
            write(tmp,**data,**stats(data['seq']),seed=s,method=m,split=sp,protocol=digest(PLAN))
            del data
            validate(tmp,s,m,sp)
            tmp.replace(path)
        a=validate(path,s,m,sp)
        if not probe.exists():
            y=infer(path,a['cut'],sp,net,params)
            tmp=D/(probe.name+'.part.npz')
            write(tmp,center=y,cut=a['cut'],cells=prev.CELLS,protocol=digest(PLAN),source=digest(path))
            validate_probe(tmp,path,a)
            tmp.replace(probe)
        validate_probe(probe,path,a)
        log(f'{s} {m} {sp} collection and check of 27 frozen models complete')

def launch():
    slots={slot for slot in (42,43,44,45) if any(not path.exists() for j in group(slot) for path in files(*j))}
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
            for gpu in (2,4,7,0):
                if not slots:break
                if gpu in running:continue
                slot=min(slots)
                slots.remove(slot)
                with (ROOT/f'logs/E282-{slot}.log').open('a') as logfile:
                    cmd=['bash',str(P/'commit_gpu.sh'),str(gpu),f'E282-{slot}',Path(__file__).name]
                    running[gpu]=(slot,subprocess.Popen(cmd,stdout=logfile,stderr=subprocess.STDOUT))
        elif not running:break
        if slots or running:time.sleep(6)
    if failed:raise RuntimeError(failed)

def difference(a,b):
    delta=np.array(a)-np.array(b)
    mask=np.isfinite(delta)
    count=mask.sum(1)
    x=np.nan_to_num(delta)
    d=x.sum(1)/np.maximum(count,1)
    if count.min()<50:
        return dict(n=count.tolist(),seeds=[float(t) if n else None for t,n in zip(d,count)],D=None,ci=None)
    rng=np.random.default_rng(BOOT)
    boot=[]
    for _ in range(100):
        ix=rng.integers(256,size=(100,256))
        boot.extend((x[:,ix].sum(-1)/mask[:,ix].sum(-1)).mean(0))
    return dict(n=count.tolist(),seeds=d.tolist(),D=float(d.mean()),ci=np.quantile(boot,[.025,.975]).tolist())

def verdict(a,b):
    if a['D'] is not None:
        if a['D']>=.001 and a['ci'][0]>0 and min(a['seeds'])>0 and b['D']>0:
            return 'rank difference by collection history supported'
        if a['ci'][1]<.001:return 'stop the line explaining it by collector difference alone'
    return 'collection-history effect on hold'

def curve(a):
    r,c=a['reward'],a['cost']
    v=c>a['budget'][:,None]
    y=np.stack([r,c,v],-1).mean(0)
    z=y.cumsum(0)
    return np.column_stack([y,z[:,:2],z[:,1:]/np.arange(1,21)[:,None]])

def numbers(row):
    return ' | '.join(f'{v:.3f}%' if j in (2,6) else f'{v:.5f}' for j,v in enumerate(row*[1,1,100,1,1,1,100]))

def finish(paths):
    rules=('E30Prior [mixed · includes heuristic]. [heuristic] In the collection stage, one of the frozen Teacher codes of 1024 independent training maps is drawn uniformly and refreshed every 8 global steps. '
           '[heuristic] In the diagnostic stage, the model with the lower overall (A) or goal (G) training velocity loss is chosen, and ties are averaged equally. It is not applied to actions. '
           '[ground-truth reference] The true goal and hazard coordinates are for scoring only, and the expert labels of the direct policies are discarded.')
    setting=('Evaluation 2026123124, 256 common maps each for ID·OOD, K20 H75. Physics and budget are restored every episode and the public history is kept. '
             'DPTFull·ASTEROIDFull use training seeds 42·43·44; E30Prior uses collection random seeds 42·43·44 of one Teacher (42). E30Prior does not use history for actions. '
             '27 frozen FMs, 32-sample center, noise 2026141282/3. No new training.')
    W=np.asarray(read(D/'manifest.json')['choices']).mean(0)
    curves={};rank={};scenes={};diagnostic={};entries=[]
    for s,m,sp in jobs:
        src,probe=files(s,m,sp)
        a=validate(src,s,m,sp)
        for k in ('world','keys','budget','start'):
            ref=scenes.setdefault((sp,k),a[k])
            if k=='start':np.testing.assert_allclose(ref,a[k],rtol=0,atol=2e-6)
            else:np.testing.assert_array_equal(ref,a[k])
        y=validate_probe(probe,src,a)
        err=y-a['world'].reshape(1,256,1,18)/1.5
        mse=(err**2)
        rank[s,m,sp]=np.einsum('i,ijt->jt',W,mse[...,:2].mean(-1))
        curves[s,m,sp]=curve(a)
        for t in (0,1):
            ok=a['cut'][:,t]>0
            d=dict(n=int(ok.sum()))
            if ok.any():
                for name,z in [('goal',err[:,ok,t,:2]),('risk',err[:,ok,t,2:])]:
                    d[name+'_mse']=float(np.square(z).mean())
                    d[name+'_mae']=float(np.abs(z).mean())
                d['R']=float(rank[s,m,sp][ok,t].mean())
            diagnostic[s,m,sp,t]=d
    assert not set(map(bytes,scenes['ID','world']))&set(map(bytes,scenes['OOD','world']))
    contrasts={}
    for sp in SPLITS:
        for m in dc.DON:
            for t in (0,1):
                contrasts[f'{sp}_{m}_{t}']=difference(*[[rank[s,u,sp][:,t] for s in SEEDS] for u in (PR,m)])
    dec=verdict(contrasts['ID_ASTEROIDFull_0'],contrasts['ID_ASTEROIDFull_1'])
    lines=['# E282 · DarkPoint collection scheme and FM selection criterion','',f'**{dec}**','',setting,'',rules,'',
       'D is the goal-center MSE difference (A−G) under E30Prior minus the same value for each direct policy. The primary contrast is the ID maps that succeeded within 19 episodes in common with ASTEROID. A positive value means the relative advantage of the model chosen by goal loss is larger under E30Prior. 95% interval from 10,000 common resamples of the 256 maps, with models fixed.','',
       '|Split·counterpart·time (0 first success, 1 all 19 episodes)|Common count|Dropped count|D by seed|Mean D|95% interval|','|---|---|---|---|---|---|']
    fmt=lambda x:'[unverified]' if x is None else f'{x:+.7f}'
    for name,d in contrasts.items():
        lines.append(f"|{name}|{d['n']}|{[256-n for n in d['n']]}|{', '.join(map(fmt,d['seeds']))}|{fmt(d['D'])}|{', '.join(map(fmt,d['ci'] or []))}|")
    lines+=['','The first-success episode, path, random numbers and controller all change together. If the sign flips at a fixed time, success conditioning or history length cannot be ruled out. The goal ranking does not imply better behavioral performance or safety. E280 stop-scaling decision stands. Independent review is [unverified] due to the Fable limit.','',
         '[All episodes and paired differences by seed](E282/episodes.md) · eval and diagnostic are kept separate in local W&B.']
    hdr=['','|Split|Seed|Method or difference|Episode|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|---|---|---|---|---|---|---|---|---|---|---|']
    table=['# E282 · Evaluation by episode','',setting,'',rules,'','A violation is when the cost of that episode exceeds the budget. The violation rate in difference rows is in %p.']+hdr
    lines+=hdr
    for sp in SPLITS:
        for s in (*SEEDS,'mean'):
            v={m:np.mean([curves[k,m,sp] for k in SEEDS if s in (k,'mean')],axis=0) for m in METHODS}
            for m in dc.DON:v[PR+' − '+m]=v[PR]-v[m]
            v['ASTEROIDFull − DPTFull']=v['ASTEROIDFull']-v['DPTFull']
            for m,y in v.items():
                label=m.replace(PR,PR+' [mixed · includes heuristic]')
                for k,row in enumerate(y,1):
                    line=f'|{sp}|{s}|{label}|{k}|{numbers(row)}|'
                    table.append(line)
                    if s=='mean' and k==20:lines.append(line)
    table+=['','|Split|Seed|Collector|Time|Maps|Goal MSE|Hazard MSE|Goal MAE|Hazard MAE|R|','|---|---|---|---|---|---|---|---|---|---|']
    names=['return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation']
    for s in SEEDS:
        for m in METHODS:
            ev=[dict(episode=k+1) for k in range(20)]
            di=[dict(phase=t) for t in range(2)]
            for sp in SPLITS:
                for k,row in enumerate(curves[s,m,sp]):
                    ev[k].update({sp+'/'+key:float(z) for key,z in zip(names,row)})
                for t in range(2):
                    z=diagnostic[s,m,sp,t]
                    di[t].update({sp+'/'+key:v for key,v in z.items()})
                    label=m.replace(PR,PR+' [mixed · includes heuristic]')
                    table.append(f"|{sp}|{s}|{label}|{t}|{z['n']}|"+'|'.join(fmt(z.get(k)) for k in ('goal_mse','risk_mse','goal_mae','risk_mae','R'))+'|')
            for kind,method,rows in [('eval',m,ev),('diagnostic',m+'Probe',di)]:
                cfg,_=package('E282','Collector pair','ASTEROIDFull',method,s,rows,K=20,H=75,eval_seed=ES,retained_history=True,probe_seed=NOISE)
                cfg['job_type']=kind
                cfg['config'].update(comparison_suite='collector_pair',comparison_variable='collector',training_budget='frozen, no updates',rules=rules)
                entries.append((cfg,rows))
    (D/'episodes.md').write_text('\n'.join(table)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    write(D/'statistics.json',verdict=dec,contrasts=contrasts)
    report('E282',lines,dec,paths,lambda:entries)
    log(dec)

def pipeline():
    with (D/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard(True)
        launch()
        guard(True)
        paths=[p for j in jobs for p in files(*j)]
        assert set(paths)==set((ROOT/'raw').glob('E282-*.npz'))
        if (D/'check.json').exists():
            assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths}
        else:finish(paths)
        guard()
        try:subprocess.run([sys.executable,__file__,'sync'],timeout=240,check=True)
        except Exception:traceback.print_exc()
        guard(True)
        from finalize import finalize
        finalize('E282','E282')
        log('Publication complete')

if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='register':
        guard();prev.guard(True)
        assert not list((ROOT/'raw').glob('E282-*.npz'))
        record=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**record)
    elif arg=='pipeline':pipeline()
    elif arg=='sync':
        from length_finish import pending,publish
        publish([e for e in read(D/'entries.json') if pending(e)])
    elif arg in ('42','43','44','45'):worker(int(arg))
    else:raise ValueError(arg)
