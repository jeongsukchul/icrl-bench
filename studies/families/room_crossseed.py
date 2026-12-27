"""E338 paired feedback diagnostic with genuine first-divergence histories."""
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
import json
import room_access as old

E='E338'
D=out(338)
PLAN=REPO/'research/protocols/20261222_room_crossseed.md'
RULES=PLAN.read_text().split('## Inputs and design')[1].split('## Pre-registered verdict')[0].strip()
GPU=P/'crossseed_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_room_338'
TASK={20:'HardNew',21:'HardDev',40:'Room40Dev'}
keys=list(itertools.product((40,20,21),SEEDS))
import hashlib
ES=2038440000
DONORS=('DPT','ASTEROID')
ARMS=['DPTFull','DPTPolicy','ASTEROIDFull','ASTEROIDPolicy']
eq=np.testing.assert_array_equal
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dst(d,s):return ROOT/'raw'/f'E338-{d}-{s}.npz'
def paths():return [dst(d,s) for d,s in keys]
def inputs(block,s):
    d=20 if block==21 else block
    weights={m+str(k):np.frombuffer(old.model(d,k,m).read_bytes(),np.uint8) for k in SEEDS for m in DONORS}
    if block==20:
        with np.load(ROOT/'raw/E56-42-DPT-ID.npz') as f:world=f['world']
        rng=np.random.default_rng([ES,d])
        goals=rng.permutation(world).reshape(-1,2,2).astype('i')
        starts=np.zeros((2,len(goals),40,2),'i')
        starts[1]=rng.integers(d,size=starts[1].shape)
        data=dict(pairs=goals,starts=starts)
    else:
        with np.load(old.dst(d,s)) as a:
            data={k:a[k] for k in ('pairs','starts','actions','rewards')}
            data['diagonal']=a['prob'][:,:,:4,0,:]
    return dict(dim=d,seed=s,eval_seed=ES if block==20 else old.ES,protocol=digest(PLAN),modelcode=digest(CODE),**data,**weights)
def meta():
    old.guard(True)
    fs=[PLAN,Path(__file__),CODE,GPU,Path(old.__file__),old.D/'manifest.json',old.D/'check.json',P/'shape_publish.py',P/'public_options.py']
    assert not {ES+i+j for i in SEEDS for j in (0,1000)} & {old.ES+i+j for i in SEEDS for j in (0,1000)}
    for p in old.paths():
        assert digest(p)==read(old.D/'check.json')['sha256'][p.name]
        fs.append(p)
    for block,s in keys:
        fs.append(inp(block,s))
        for m in DONORS:fs.append(old.model(40 if block==40 else 20,s,m))
        with np.load(inp(block,s)) as a:
            for k,v in inputs(block,s).items():eq(a[k],v)
    return dict(experiment_id=E,baseline=list(DONORS),comparison_suite='room_crossseed',
        comparison_variable='evaluation_seed_cross',methods=ARMS,seeds=list(SEEDS),eval_seed=ES,dev_seed=old.ES,
        attempts=1,tags=[E,'icrl-comparison','darkroom-crossseed'],training_budget='0 frozen E83 E85',
        evaluation_protocol='3x3 first reward ID/OOD up to K40 H200/400 retained history',
        primary='HardNew OOD DPT collector ASTEROID response effect s42 minus s44 pp',
        trigger='9 verified files',template='paired effects, matrices, counts, controls, W&B',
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
    if d==40:
        upload(src)
        args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu crossseed_gpu.py '+src.name+' '+f.name+' '+sig+' a6000']
    else:args=[sys.executable,'-Bu',str(GPU),str(src),str(f),sig,'v100']
    with (ROOT/'logs'/f'E338-{d}-{s}.log').open('a') as fh:
        while True:
            guard()
            v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
            if v.returncode!=75:break
            time.sleep(15)
        v.check_returncode()
    if d==40:
        sha=ssh('cd '+R+' && sha256sum '+f.name).split()[0]
        tmp=f.with_suffix('.incoming')
        sync(HOST+':'+R+'/'+f.name,str(tmp))
        assert digest(tmp)==sha and not f.exists()
        tmp.replace(f)
    log(f'E338 {TASK[d]} s{s} first reward queries complete')
def checked(block,s):
    d=20 if block==21 else block
    with np.load(dst(block,s)) as a,np.load(inp(block,s)) as b:
        assert a['signature']==digest(inp(block,s)) and a['dim']==d and a['seed']==s
        assert a['device'] in ((1,2,3) if d==40 else (0,1,2,4,5,6,7))
        for k in ('pairs','starts'):eq(a[k],b[k])
        g=a['pairs'];start=a['starts'];u=a['actions'];r=a['rewards'];v=a['prob'].astype(float)
        ix=a['index'];pos=a['pos'];lens=a['lengths'];q=a['query'];sha=a['tokens'].item()
        eq(a['local_start'],lens//(10*d)*(10*d))
        eq(a['evaluators'],SEEDS)
        if block!=20:
            for k in ('actions','rewards'):eq(a[k],b[k])
            eq(v[:,:,s-42],b['diagonal'])
            with np.load(old.dst(d,s)) as orig:
                for k in ('tokens','index','lengths','query','pos'):eq(a[k],orig[k])
    h=d*10;T=h*40;n=len(g)
    assert u.shape==(2,2*n,T) and r.shape==(*u.shape,2)
    assert v.shape==(len(ix),2,3,4,5) and np.isfinite(v).all() and v.min()>=0
    np.testing.assert_allclose(v.sum(-1),1,atol=1e-6,rtol=0)
    assert u.min()>=-1 and u.max()<=4
    hasher=hashlib.sha256()
    count=0;excluded=[];novel=[]
    for donor in range(2):
        for sid in range(2):
            actions=u[donor,sid*n:(sid+1)*n]
            reward=r[donor,sid*n:(sid+1)*n]
            pre=np.zeros((n,T,2),int);post=np.empty_like(pre)
            for t in range(T):
                pre[:,t]=post[:,t-1] if t%h else start[sid,:,t//h]
                post[:,t]=(pre[:,t]+MOVES[actions[:,t]]).clip(0,d-1)
            active=actions>=0
            matches=(post[:,:,None]==g[:,None]).all(-1)&active[:,:,None]
            eq(matches,reward)
            anyhit=matches.any(2)
            lengths=np.where(anyhit.any(1),anyhit.argmax(1)+1,T)
            eq(active,np.arange(T)<lengths[:,None])
            miss=~anyhit.any(1);end=(lengths%h==0)&~miss
            ids=np.flatnonzero(~(miss|end))
            excluded.append([donor,sid,int(miss.sum()),int(end.sum()),int((lengths[ids]<h).sum()),int((lengths[ids]>h).sum())])
            for k in ids:
                L=lengths[k];a=np.arange(L);w=matches[k,L-1].argmax()
                eq(ix[count],[donor,sid,k,w]);eq(lens[count],L);eq(pos[count],g[k,w])
                eq(q[count],np.float32([*(g[k,w]*2/(d-1)-1),L//h/40,L%h/h]))
                tokens=np.zeros((2,T,13),'f')
                tokens[:,:L,:12]=np.column_stack((pre[k,:L]*2/(d-1)-1,a//h/40,a%h/h,
                    np.eye(5)[actions[k,:L]],post[k,:L]*2/(d-1)-1,a%h==h-1))
                tokens[1,L-1,12]=1
                hasher.update(tokens.tobytes())
                candidates=(post[k,L-1]+MOVES).clip(0,d-1)
                novel.append(~(candidates[:,None,:]==post[k,None,:L,:]).all(2).any(1))
                count+=1
    assert count==len(ix) and hasher.hexdigest()==sha
    first=v[lens<h]
    err=float(np.max(np.abs(first[:,:,:,1::2]-first[:,:,:,::2]),initial=0))
    assert err<1e-4
    use=lens>h
    b=(v[:,0]*np.asarray(novel)[:,None,None,:]).sum(-1)
    return ix[use],v[use,...,4],b[use],excluded,err

def effect(vals,ids,boot):
    n=boot.shape[1]
    sides=[vals[ids[:,4]==s] for s in SEEDS]
    seeds=[float(x.mean()) if len(x) else None for x in sides]
    weights=np.bincount(ids[:,2],minlength=n)
    totals=np.bincount(ids[:,2],weights=vals,minlength=n)
    cnt=weights[boot].sum(1)
    draws=totals[boot].sum(1)[cnt>0]/cnt[cnt>0]
    return dict(mean=float(vals.mean()),ci=np.percentile(draws,[2.5,97.5]).tolist(),
                seeds=seeds,pairs=int((weights>0).sum()),rows=len(vals))
def verdict(m):
    dec='on hold'
    if m['pairs']>=20 and None not in m['seeds']:
        if m['mean']>=7 and m['ci'][0]>0 and min(m['seeds'])>0:dec='supported'
        elif m['ci'][1]<7:dec='rejected'
    return dec+' · hypothesis that on HardNew OOD DPT collection, the ASTEROID earlier-episode masking effect on the same paths is at least 7%p larger at evaluation seed 42 than at 44'

def decompose(x):
    policy=((x[0,0]-x[0,2])+(x[2,0]-x[2,2]))/2
    route=((x[0,0]-x[2,0])+(x[0,2]-x[2,2]))/2
    np.testing.assert_allclose(policy+route,x[0,0]-x[2,2],atol=1e-8)
    return dict(model=float(policy),route=float(route),diagonal=float(x[0,0]-x[2,2]))

def summarize(data,ids,boot):
    # data axes: eligible histories, evaluation seeds. Bootstrap the same goal pairs across columns.
    matrix=np.array([data[ids[:,4]==s].mean(axis=0) for s in SEEDS])
    return dict(matrix=matrix.tolist(),pooled=effect(data.mean(1),ids,boot),
                by_model=data.mean(0).tolist(),M=effect(data[:,0]-data[:,2],ids,boot),
                decomposition=decompose(matrix))

def qualifies(c):
    a,b=c['A'],c['B']
    return (a['pooled']['pairs']>=20 and None not in a['pooled']['seeds'] and
        a['pooled']['mean']>=7 and a['pooled']['ci'][0]>0 and min(a['by_model'])>0 and b['pooled']['ci'][0]>=-2)

def fmt(x):
    return f"{x['mean']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
def numbers(z):
    return ' / '.join('missing' if v is None else f'{v:+.3f}' for v in z)

def finish():
    stats={};counts=[];jobs=[]
    summary=['|Data|Split|Collection|Evaluation [mixed · includes heuristic]|A mean [95%]|B mean [95%]|A42−A44 [95%]|A42−A44 per collection 42·43·44|Pairs|Rows|','|---|---|---|---|---|---|---|---|---:|---:|']
    matrix=['|Data|Split|Collection|Evaluation [mixed · includes heuristic]|Metric|Collection 42 evaluation 42·43·44|Collection 43 evaluation 42·43·44|Collection 44 evaluation 42·43·44|Diagonal difference|Model term|Path term|','|---|---|---|---|---|---|---|---|---:|---:|---:|']
    table=['|Data|Split|Collection|Evaluation|Seed|Stop without reward %|Stop with reward %|Response %p|Unvisited %|Response versus DPTFull %p|Versus ASTEROIDFull %p|','|---|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    for block,case in TASK.items():
        d=40 if block==40 else 20
        n=d*d//10
        boot=np.random.default_rng(2038450000+d).integers(n,size=(10000,n))
        parts=[checked(block,s) for s in SEEDS]
        counts.extend([[case,s,a[3],a[4]] for s,a in zip(SEEDS,parts)])
        ids=np.concatenate([np.column_stack((q[0],np.full(len(q[0]),s))) for s,q in zip(SEEDS,parts)])
        stop=np.concatenate([q[1] for q in parts])*100
        novel=np.concatenate([q[2] for q in parts])*100
        rows={(s,m):dict(query=1) for s in SEEDS for m in ARMS}
        stats[case]={}
        for sid,sp in enumerate(SPLITS):
            stats[case][sp]={}
            for h,donor in enumerate(DONORS):
                use=(ids[:,0]==h)&(ids[:,1]==sid)
                y=stop[use,1]-stop[use,0]
                miss,hit=stop[use].mean(0)
                response=y.mean(0);movement=novel[use].mean(0)
                result=stats[case][sp][donor]={}
                for j,model in enumerate(DONORS):
                    i=2*j
                    result[model]={}
                    for label,vals in [('A',y),('B',novel[use])]:
                        t=result[model][label]=summarize(vals[:,:,i+1]-vals[:,:,i],ids[use],boot)
                        u=t['decomposition']
                        matrix.append(f"|{case}|{sp}|{donor}|{model}|{label}|"+'|'.join(numbers(x) for x in t['matrix'])+f"|{u['diagonal']:+.3f}|{u['model']:+.3f}|{u['route']:+.3f}|")
                    a,b=result[model].values()
                    z=a['M']
                    summary.append(f"|{case}|{sp}|{donor}|{model}|{fmt(a['pooled'])}|{fmt(b['pooled'])}|{fmt(z)}|{numbers(z['seeds'])}|{z['pairs']}|{z['rows']}|")
                for l,s in enumerate(SEEDS):
                    for j,m in enumerate(ARMS):
                        rr=response[l,j]
                        vals=dict(miss=miss[l,j],hit=hit[l,j],response=rr,novel=movement[l,j],vs_dpt=rr-response[l,0],vs_asteroid=rr-response[l,2])
                        row=rows[s,m]
                        prefix=f'{sp}/{donor}/'
                        row.update({prefix+k:float(v/100) for k,v in vals.items()})
                        row[prefix+'n']=int(use.sum())
                        label=m+(' [mixed · includes heuristic]' if j%2 else '')
                        table.append(f'|{case}|{sp}|{donor}|{label}|{s}|'+ '|'.join(f'{v:.5f}' for v in vals.values())+'|')
        for (s,m),row in rows.items():
            md,rr=package(E,'DarkRoom CrossSeed',case+('-ASTEROIDFull' if m=='DPTFull' else '-DPTFull'),case+'-'+m,s,[row],
                          eval_seed=ES if block==20 else old.ES,K=40,H=10*d,history='retained',collector_seeds=list(SEEDS),rules=RULES)
            md['config'].update(comparison_suite='room_crossseed',comparison_variable='evaluation_seed_cross',training_budget='0 frozen E83 E85')
            jobs.append((md,rr))
    primary=stats['HardNew']['OOD']
    m=primary['DPT']['ASTEROID']['A']['M']
    dec=verdict(m)
    eligible=all(qualifies(primary[donor]['ASTEROID']) for donor in DONORS)
    lines=['# E338 · DarkRoom crossing collection paths and evaluation models','',dec,'',
           f"Primary contrast {fmt(m)}%p. Per collection seed {numbers(m['seeds'])}%p. Long-run review condition "+('met' if eligible else 'not met')+'.','',RULES,'',
           'A and B are Policy−Full compared on the same paths. 95% intervals from resampling goal pairs. Unit %p. The diagonal difference is the difference between collection and evaluation both at 42 and both at 44.',
           '',*summary,'',*matrix,'',*table,'','|Data|Seed|Collection|Split|Undiscovered|Episode end|Mid first episode|Eligible|','|---|---|---|---|---|---|---|---|']
    for case,s,ex,err in counts:
        for h,sid,miss,end,first,n in ex:lines.append(f'|{case}|{s}|{DONORS[h]}|{SPLITS[sid]}|{miss}|{end}|{first}|{n}|')
    lines+=['','[Statistics](E338/statistics.json) · Fable limit [unverified]']
    assert len(jobs)==36
    write(D/'statistics.json',verdict=dec,stats=stats,counts=counts,eligible=eligible)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report(E,lines,dec,paths(),lambda:jobs)
    log(E+' '+dec)

def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(40,s).exists() for s in SEEDS):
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
            print(k,len(bank['pairs']))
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
