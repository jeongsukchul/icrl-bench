"""E334. Frozen policies on reconstructed and fresh random walks."""
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
import json
import room_spread as old

E='E334'
D=out(334)
PLAN=REPO/'research/protocols/20261222_room_exposure.md'
RULES=PLAN.read_text().split('## Inputs and design')[1].split('## Pre-registered verdict')[0].strip()
GPU=P/'exposure_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_room_334'
TASK=old.TASK
keys=old.keys
import hashlib
ES=2026125334
SETS=("Archive","Fresh","ID","OOD")
ARMS=old.KINDS
eq=np.testing.assert_array_equal
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dst(d,s):return ROOT/'raw'/f'E334-{d}-{s}.npz'
def paths():return [dst(d,s) for d,s in keys]
def inputs(d,s):
    bank=old.bank(d,s)
    cells=np.indices((d,d)).reshape(2,-1).T
    np.random.RandomState(0).shuffle(cells)
    test=bank['world'];eq(cells[-len(test):],test)
    train=cells[np.arange(512)%(len(cells)-len(test))]
    e=83 if d==20 else 84
    demo=np.random.default_rng([s,e,221]).choice(512,32,replace=False)
    return dict(dim=d,seed=s,eval_seed=ES,protocol=digest(PLAN),modelcode=digest(CODE),
                train=train,test=test,demo=demo,**{k:bank[k] for k in old.FILES})
def meta():
    old.guard(True)
    fs=[PLAN,Path(__file__),CODE,GPU,Path(old.__file__),old.D/'manifest.json',
        P/'shape_publish.py',P/'public_options.py',P/'prefix_run.py',P/'prefix_world.py',P/'prefix_spec.py']
    for d,s in keys:
        fs.append(inp(d,s))
        with np.load(inp(d,s)) as b:
            for k,v in inputs(d,s).items():eq(b[k],v)
        for m in ARMS:
            f=old.model(d,s,m).with_suffix('.json')
            rows=read(f)['rows']
            assert len(rows)==40 and rows[-1]['train/updates']==4000
            assert rows[-1]['train/labels']==(1280 if m=='ASTEROID' else 512*40)*10*d
            fs.append(f)
    return dict(experiment_id=E,baseline=['DPT','ASTEROID'],comparison_suite='room_exposure',
        comparison_variable='archive_and_fresh',methods=ARMS,seeds=list(SEEDS),eval_seed=ES,
        noise_seed=2027400334,attempts=1,tags=[E,'icrl-comparison','darkroom-exposure'],
        training_budget='0 frozen E83 E84',evaluation_protocol='offline Archive Fresh ID OOD K40 H100/200 retained',
        primary='Hard Fresh ASTEROID-Gaussian8 post first reward stop pp',trigger='6 verified files',
        template='policy probabilities, supervision counts, paired CIs and W&B',
        files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')
def upload(f):
    sync(str(f),HOST+':'+R+'/'+f.name)
    assert ssh('cd '+R+' && sha256sum '+f.name).split()[0]==digest(f)
def worker(key):
    guard()
    d,s=key
    f=dst(d,s)
    if f.exists():return
    src=inp(d,s)
    sig=digest(src)
    if d==20:
        upload(src)
        args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu exposure_gpu.py '+src.name+' '+f.name+' '+sig+' a6000']
    else:args=[sys.executable,'-Bu',str(GPU),str(src),str(f),sig,'v100']
    with (ROOT/'logs'/f'E334-{d}-{s}.log').open('a') as fh:
        while True:
            guard()
            v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
            if v.returncode!=75:break
            time.sleep(15)
        v.check_returncode()
    if d==20:
        sha=ssh('cd '+R+' && sha256sum '+f.name).split()[0]
        tmp=f.with_suffix('.incoming')
        sync(HOST+':'+R+'/'+f.name,str(tmp))
        assert digest(tmp)==sha and not f.exists()
        tmp.replace(f)
    log(f'E334 {TASK[d]} s{s} first reward queries complete')

def exposure(data,hit,first,goal,demo,h,online):
    assert data.shape==(4000,64,2)
    row,t=data.reshape(-1,2).T
    assert row.min()>=0 and t.min()>=0
    if online:
        assert (row<np.repeat(32*np.arange(1,41),6400)).all()
        eq(t//h,row//32)
        take=row<32
        row,t=row[take],t[take]
        length=np.maximum(1,goal[demo[row]].sum(1))
        stop=t>=length
        immediate=t==length
    else:
        assert row.max()<512 and t.max()<40*h
        stop=(t%h>0)&hit[row,t-1]
        immediate=(t%h>0)&(t==first[row])
    assert np.all(~immediate|stop)
    def unique(mask):return int(len(np.unique(row[mask]*40*h+t[mask])))
    metrics=[len(row),int(stop.sum()),unique(stop),int(immediate.sum()),unique(immediate)]
    return metrics,np.unique(row[immediate])

def checked(d,s):
    with np.load(dst(d,s)) as a,np.load(inp(d,s)) as b:
        assert a['signature']==digest(inp(d,s)) and a['dim']==d and a['seed']==s
        assert a['device'] in ((1,2,3) if d==20 else (0,2,4,7,1,5,6))
        u=a['actions'];starts=a['starts'];goal=a['goals'];ids=a['ids'];prob=a['prob'].astype(float)
        h=10*d;T=40*h;n=d*d//5
        eq(goal,np.concatenate([b['train'],b['train'],b['test'],b['test']]))
        eq(starts[:-n],0)
        rng=np.random.default_rng([ES,d,s])
        eq(u[512:1024],rng.integers(5,size=(512,T),dtype=np.uint8))
        eq(u[1024:1024+n],rng.integers(5,size=(n,T),dtype=np.uint8))
        eq(u[1024:1024+n],u[-n:])
        eq(starts[-n:],rng.integers(d,size=(n,40,2),dtype=np.int32))
        assert u.shape==(1024+2*n,T) and u.min()>=0 and u.max()<5
        x,y=starts.transpose(2,0,1).copy()
        hit=np.empty_like(u,bool)
        for i in range(h):
            act=u[:,i::h]
            x=(x+(act==0)-(act==1)).clip(0,d-1)
            y=(y+(act==2)-(act==3)).clip(0,d-1)
            hit[:,i::h]=(x==goal[:,0,None])&(y==goal[:,1,None])
        first=np.where(hit.any(1),hit.argmax(1)+1,T+1)
        eq(first,a['first'])
        eq(ids,np.flatnonzero((first<=T)&(first%h!=0)))
        eq(a['query'],np.float32(np.column_stack((goal[ids]*2/(d-1)-1,first[ids]//h/40,first[ids]%h/h))))
        assert prob.shape==(len(ids),5,8,5) and np.isfinite(prob).all() and prob.min()>=0
        np.testing.assert_allclose(prob.sum(-1),1,atol=1e-6,rtol=0)
        eq(prob[:,:3],np.broadcast_to(prob[:,:3,:1],prob[:,:3].shape))
        off,seen=exposure(a['offline'],hit,first,goal,b['demo'],h,False)
        on,_=exposure(a['online'],hit,first,goal,b['demo'],h,True)
    p=prob.mean(2)
    keep=((goal[ids,None]+MOVES).clip(0,d-1)==goal[ids,None]).all(-1)
    stay=(p*keep[:,None]).sum(2)
    subset=np.repeat(np.arange(4),[512,512,n,n])
    gn=np.concatenate([np.arange(512)%(4*n)]*2+[np.arange(n)]*2)
    exclusions=[]
    for j in range(4):
        t=first[subset==j]
        exclusions.append([int((t>T).sum()),int((t%h==0).sum()),int((subset[ids]==j).sum())])
    return dict(groups=subset[ids],goals=gn[ids],seen=np.isin(ids,seen),stop=p[:,:,4],stay=stay,
        exposure=[off,on],excluded=exclusions)
def contrast(delta,g,seed,bs):
    n=bs.shape[1]
    weights=np.bincount(g,minlength=n);total=np.bincount(g,weights=delta,minlength=n)
    denom=weights[bs].sum(1)
    sample=total[bs].sum(1)[denom>0]/denom[denom>0]
    return dict(mean=float(delta.mean()),ci=np.percentile(sample,[2.5,97.5]).tolist(),
        seeds=[float(delta[seed==s].mean()) if (seed==s).any() else None for s in SEEDS],
        goals=int((weights>0).sum()),rows=len(delta))
def verdict(r):
    dec='on hold'
    if r['goals']>=80 and None not in r['seeds']:
        if r['mean']>=10 and r['ci'][0]>0 and min(r['seeds'])>0:dec='supported'
        elif r['ci'][1]<10:dec='rejected'
    return dec+' · hypothesis that on new random paths of Hard training goals, the stop probability of ASTEROID right after the first reward is at least 10%p higher than that of Gaussian8'
def finish():
    stats={};jobs=[];counts=[];subsets=[];excluded=[]
    table=['|Difficulty|Data|Policy|Stop %|Stay %|Stop versus DPT %p|Versus ASTEROID %p|','|---|---|---|---:|---:|---:|---:|']
    effects=['|Difficulty|Data|Stop contrast|%p [95%]|Seeds 42·43·44|Goals|Rows|','|---|---|---|---|---|---:|---:|']
    for d,case in TASK.items():
        data=[checked(d,s) for s in SEEDS]
        stats[case]={}
        for s,v in zip(SEEDS,data):
            counts.append([case,s,*v['exposure']])
            excluded.append([case,s,v['excluded']])
            for i,m in enumerate(ARMS):
                row=dict(query=1)
                for j,label in enumerate(SETS):
                    mask=v['groups']==j
                    assert mask.any()
                    p=v['stop'][mask].mean(0)
                    row.update({label+'/'+k:float(x) for k,x in dict(stop=p[i],stay=v['stay'][mask,i].mean(),
                        vs_dpt=p[i]-p[0],vs_asteroid=p[i]-p[1],eligible=mask.sum()).items()})
                scope='demo_lower_bound' if i==1 else 'offline_reconstructed'
                for k,x in zip(('draws','post','unique_post','first','unique_first'),v['exposure'][int(i==1)]):
                    row[scope+'/'+k]=x
                md,rr=package(E,'DarkRoom Exposure',case+('-ASTEROID' if i==0 else '-DPT'),case+'-'+m,s,
                    [row],eval_seed=ES,K=40,H=10*d,history='retained',noise_seed=2027400334,rules=RULES)
                md['config'].update(comparison_suite='room_exposure',comparison_variable='archive_and_fresh',training_budget='0 frozen E83 E84')
                jobs.append((md,rr))
        allv={k:np.concatenate([v[k] for v in data]) for k in ('groups','goals','seen','stop','stay')}
        seed=np.concatenate([np.full(len(v['groups']),s) for s,v in zip(SEEDS,data)])
        for j,label in enumerate(SETS):
            use=allv['groups']==j
            score=allv['stop'][use]*100
            stay=allv['stay'][use]*100
            g=allv['goals'][use]
            n=d*d//5*(4 if j<2 else 1)
            boot=np.random.default_rng([2027390334,d,j]).integers(n,size=(10000,n))
            result=stats[case][label]={}
            a=score.mean(0)
            for i,m in enumerate(ARMS):
                table.append(f'|{case}|{label}|{m}|{a[i]:.4f}|{stay[:,i].mean():.4f}|{a[i]-a[0]:+.4f}|{a[i]-a[1]:+.4f}|')
                if i==1:continue
                key='ASTEROID-'+m
                c=result[key]=contrast(score[:,1]-score[:,i],g,seed[use],boot)
                lo,hi=c['ci']
                means=', '.join(f'{x:+.3f}' if x is not None else 'missing' for x in c['seeds'])
                effects.append(f"|{case}|{label}|{key}|{c['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}]|{means}|{c['goals']}|{c['rows']}|")
            if not j:
                for seen in (False,True):
                    ix=allv['seen'][use]==seen
                    subsets.append([case,seen,int(ix.sum()),score[ix].mean(0).tolist() if ix.any() else None])
    dec=verdict(stats['Hard']['Fresh']['ASTEROID-Gaussian8'])
    five=all(y[1]>=5*x[1] and x[1]>0 for case,s,x,y in counts if case=='Hard')
    lines=['# E334 · DarkRoom training opportunities after the first reward and new-path diagnostic','',dec,'',RULES,'',
        'The condition that, for all three Hard seeds, the lower bound of previous-reward stop queries in the initial demonstrations is at least 5 times that of the fixed data is '+('met' if five else 'not met')+'. This is not a causal effect.',
        '',*effects,'',*table,'','|Difficulty|Seed|Target|Sampled|Previous reward|Unique|Right after first reward|Unique|','|---|---|---|---:|---:|---:|---:|---:|']
    for case,s,x,y in counts:
        for name,v in [('fixed-history reconstruction',x),('ASTEROID initial-demonstration lower bound',y)]:
            lines.append('|'+case+'|'+str(s)+'|'+name+'|'+'|'.join(map(str,v))+'|')
    lines+=['','Stop probability by whether the policy training sampling is reconstructed from the Archive. ASTEROID is the comparison value on the same queries.',
        '|Difficulty|Sampling|Rows|DPT %|ASTEROID %|Point %|Gaussian8 %|FM8 %|','|---|---|---:|---:|---:|---:|---:|---:|']
    for case,flag,n,v in subsets:
        lines.append(f'|{case}|{flag}|{n}|'+('|'.join(f'{x:.3f}' for x in v) if v else '—|—|—|—|—')+'|')
    lines+=['','|Difficulty|Seed|Data|Undiscovered|Episode end|Eligible|','|---|---|---|---:|---:|---:|']
    for case,s,ex in excluded:
        for k,(x,y,z) in zip(SETS,ex):lines.append(f'|{case}|{s}|{k}|{x}|{y}|{z}|')
    lines+=['','[Statistics](E334/statistics.json) · Fable limit [unverified]']
    assert len(jobs)==30
    write(D/'statistics.json',verdict=dec,stats=stats,counts=counts,excluded=excluded,subsets=subsets,five=five)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report(E,lines,dec,paths(),lambda:jobs)
    log(E+' '+dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(20,s).exists() for s in SEEDS):
            ssh('umask 077; mkdir -p '+R)
            upload(GPU)
            upload(CODE)
        with ThreadPoolExecutor(6) as pool:list(pool.map(worker,keys))
        guard(True)
        finish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],check=True,timeout=360)
    except sub.SubprocessError as err:log(str(err))
    guard(True)
    from finalize import finalize
    finalize(E,E)
    log(E+' verification and publishing complete')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        old.guard(True)
        assert not any(f.exists() for f in paths())
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        for k in keys:
            bank=inputs(*k)
            print(k,len(bank['train']))
            write(inp(*k),**bank)
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
