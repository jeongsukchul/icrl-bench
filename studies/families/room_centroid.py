"""E331: fixed-history, first-reward decision, paired center and residual contrasts."""
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
import json
import room_spread as old

E='E331'
D=out(331)
PLAN=REPO/'research/protocols/20261222_room_centroid.md'
RULES=PLAN.read_text().split('## Inputs and rules')[1].split('## Measurement and verdict')[0].strip()
GPU=P/'centroid_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_room_331'
TASK=old.TASK
keys=old.keys
DONORS=('DPTFull','ASTEROIDFull','Gaussian8Full','FM8Full')
TYPES=('Gaussian8','FM8')
MODES=('Full','Mean','One','Shift','Swap')
ARMS=['DPT','ASTEROID','Point']+[k+m for k in TYPES for m in MODES]
PAIRS=[('Full','Mean'),('Mean','One'),('Full','One'),('Shift','One'),('Full','Swap')]
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dst(d,s):return ROOT/'raw'/f'E331-{d}-{s}.npz'
def paths():return [dst(d,s) for d,s in keys]
eq=np.testing.assert_array_equal
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])
def inputs(d,s):
    n=d*d//5
    h=d*10
    bank=old.bank(d,s)
    hist=[];pos=[];query=[];idx=[];lens=[];ex=[];maps=[]
    for sid,sp in enumerate(SPLITS):
        for j,method in enumerate(DONORS):
            r,first=old.checked(d,s,method)
            with np.load(old.dst(d,s,method)) as f:u=f['actions'][sid]
            t=first[sid]
            ok=(t<=40*h)&(t%h!=0)
            ex.append([sid,j,int((t>40*h).sum()),int(((t<=40*h)&(t%h==0)).sum()),int(ok.sum())])
            inds=np.flatnonzero(ok)
            assert len(inds)>1
            order=np.arange(len(inds))
            maps.extend(len(idx)+(order[:,None]+1+np.arange(64)%(len(inds)-1))%len(inds))
            for g in inds:
                length=int(t[g])
                a=u[g].reshape(-1)[:length]
                start=bank['starts'][sid,g]
                p=np.empty((length,2),np.int32)
                end=np.empty_like(p)
                for v in range(length):
                    p[v]=start[v//h] if v%h==0 else end[v-1]
                    end[v]=np.minimum(np.maximum(p[v]+MOVES[a[v]],0),d-1)
                hit=(end==bank['world'][g]).all(1)
                assert hit.sum()==1 and hit[-1]
                ix=np.arange(length)
                z=np.zeros((40*h,13),np.float32)
                z[:length]=np.column_stack((p*2/(d-1)-1,ix//h/40,ix%h/h,np.eye(5)[a],end*2/(d-1)-1,ix%h==h-1,hit))
                hist.append(z);pos.append(end[-1]);idx.append((sid,j,g));lens.append(length)
                query.append([*(end[-1]*2/(d-1)-1),length//h/40,length%h/h])
    return dict(dim=d,seed=s,protocol=digest(PLAN),modelcode=digest(CODE),
        index=np.array(idx),count=np.array(lens,'i'),excluded=np.array(ex),pos=np.array(pos),
        query=np.array(query,'f'),history=np.array(hist),swap=np.array(maps,'i'),
        **{k:bank[k] for k in old.FILES})
def meta():
    old.guard(True)
    recorded=read(old.D/'check.json')['sha256']
    fs=[PLAN,Path(__file__),CODE,GPU,Path(old.__file__),old.D/'manifest.json',old.D/'check.json',
        P/'shape_publish.py',P/'public_options.py']
    for d,s in keys:
        fs.append(inp(d,s))
        for m in DONORS:
            f=old.dst(d,s,m)
            assert digest(f)==recorded[f.name]
            fs.append(f)
    return dict(experiment_id=E,baseline=['DPT','ASTEROID','Gaussian8Mean','FM8Mean'],
        comparison_suite='room_centroid',comparison_variable='latent_center_and_residual',
        methods=ARMS,seeds=list(SEEDS),eval_seed=old.ES,noise_seed=2027400331,attempts=1,
        tags=[E,'icrl-comparison','darkroom-centroid'],training_budget='0 frozen E83 E84',
        evaluation_protocol='offline first reward ID/OOD K40 H100/200 retained history',
        primary='Hard OOD Gaussian8 Full-Mean on Gaussian8 histories, stay pp',
        trigger='6 verified files',template='paired effects, counts, controls, W&B',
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
        args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu centroid_gpu.py '+src.name+' '+f.name+' '+sig+' a6000']
    else:args=[sys.executable,'-Bu',str(GPU),str(src),str(f),sig,'v100']
    with (ROOT/'logs'/f'E331-{d}-{s}.log').open('a') as fh:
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
    log(f'E331 {TASK[d]} s{s} first reward queries complete')
def checked(d,s):
    with np.load(dst(d,s)) as a,np.load(inp(d,s)) as b:
        assert a['signature']==digest(inp(d,s)) and a['dim']==d and a['seed']==s
        for k in ('pos','index','count','swap'):eq(a[k],b[k])
        ix=a['index'];swap=a['swap'];pos=a['pos'];p=a['prob'].astype('d')
        z=a['z']
        assert z.shape==(2,len(ix),64,9,2) and np.isfinite(z).all()
        assert (ix[swap,:2]==ix[:,None,:2]).all() and (ix[swap,2]!=ix[:,None,2]).all()
        assert p.shape==(len(ix),64,13,5) and np.isfinite(p).all() and p.min()>=0
        np.testing.assert_allclose(p.sum(-1),1,atol=2e-6)
        keep=((pos[:,None]+MOVES).clip(0,d-1)==pos[:,None]).all(-1)
        q=p.mean(1)
        return ix,(q*keep[:,None]).sum(2),q[...,4],b['excluded']
def contrasts(a,v,goals,seeds,boot,n):
    diff=(a-v)*100
    x=np.bincount(goals,weights=diff,minlength=n)
    c=np.bincount(goals,minlength=n)
    draws=x[boot].sum(1)/c[boot].sum(1)
    return dict(mean=float(diff.mean()),ci=np.percentile(draws,[2.5,97.5]).tolist(),
        seeds=[float(diff[seeds==s].mean()) if np.any(seeds==s) else None for s in SEEDS],
        goals=int((c>0).sum()),rows=len(diff))
def finish():
    stats={};jobs=[];counts=[]
    table=['|Difficulty|Split|Collector|Method|Next-reward probability %|Stop probability %|Versus DPT %p|Versus ASTEROID %p|','|---|---|---|---|---:|---:|---:|---:|']
    effects=['|Difficulty|Split|Collector|Difference|Next-reward difference %p [95%]|Per-seed %p|Goals|Rows|','|---|---|---|---|---:|---|---:|---:|']
    for d,case in TASK.items():
        data=[checked(d,s) for s in SEEDS]
        n=d*d//5
        draw=np.random.default_rng(2027390331+d).integers(n,size=(10000,n))
        stats[case]={}
        for s,(idx,stay,stop,excluded) in zip(SEEDS,data):
            counts.append([d,s,excluded.tolist()])
            for j,m in enumerate(ARMS):
                r=dict(query=1)
                for sid,sp in enumerate(SPLITS):
                    for h,donor in enumerate(DONORS):
                        ix=(idx[:,0]==sid)&(idx[:,1]==h)
                        v=stay[ix].mean(0)
                        for metric,val in [('stay',v[j]),('stop',stop[ix,j].mean()),('n',int(ix.sum())),
                                           ('vs_dpt',v[j]-v[0]),('vs_asteroid',v[j]-v[1])]:
                            r[f'{sp}/{donor}/{metric}']=val
                base=m.split('8')[0]+'8Mean' if j>=3 and not m.endswith('Mean') else ('ASTEROID' if j==0 else 'DPT')
                md,row=package(E,'DarkRoom centroid',case+'-'+base,case+'-'+m,s,[r],eval_seed=old.ES,
                    K=40,H=10*d,history='retained',trials_per_split=n,noise_seed=2027400331,rules=RULES)
                md['config'].update(comparison_suite='room_centroid',comparison_variable='latent_center_and_residual',
                                    training_budget='0 frozen E83 E84')
                jobs.append((md,row))
        ids=np.concatenate([np.column_stack((q[0],np.full(len(q[0]),s))) for s,q in zip(SEEDS,data)])
        stay=np.concatenate([q[1] for q in data])
        stop=np.concatenate([q[2] for q in data])
        for sid,sp in enumerate(SPLITS):
            stats[case][sp]={}
            for j,donor in enumerate(DONORS):
                ix=(ids[:,0]==sid)&(ids[:,1]==j)
                scores=stay[ix]
                v=scores.mean(0)*100;u=stop[ix].mean(0)*100
                for i,m in enumerate(ARMS):
                    table.append(f'|{case}|{sp}|{donor}|{m}|{v[i]:.5f}|{u[i]:.5f}|{v[i]-v[0]:+.5f}|{v[i]-v[1]:+.5f}|')
                result=stats[case][sp][donor]={}
                for k,(a,b) in itertools.product(TYPES,PAIRS):
                    key=k+a+'-'+b
                    c=result[key]=contrasts(scores[:,ARMS.index(k+a)],scores[:,ARMS.index(k+b)],ids[ix,2],ids[ix,3],draw,n)
                    l,h=c['ci']
                    means=', '.join(f'{m:+.4f}' if m is not None else 'missing' for m in c['seeds'])
                    effects.append(f"|{case}|{sp}|{donor}|{key}|{c['mean']:+.4f} [{l:+.4f}, {h:+.4f}]|{means}|{c['goals']}|{c['rows']}|")
    q=stats['Hard']['OOD']['Gaussian8Full']['Gaussian8Full-Mean']
    dec='on hold'
    if q['goals']>=30 and None not in q['seeds']:
        if q['mean']>=1 and q['ci'][0]>0 and min(q['seeds'])>0:dec='supported'
        elif q['ci'][1]<1:dec='rejected'
    dec+=' · hypothesis that on Hard OOD, with the Gaussian8 mean fixed, sample spread raises the next-reward probability right after discovery by at least 1%p'
    lines=['# E331 · DarkRoom separating center and spread on the same history','',dec,'',RULES,'',
        'Only offline action probabilities were measured. The next-reward probability also includes actions that cannot move at the boundary. Seeds are in the order 42·43·44. Existing maps are reused, and this is a conditional comparison on the current queries.','',
        *effects,'',*table,'','|Grid|Seed|Split|Collector|Undiscovered|Discovered at episode end|Used|','|---|---|---|---|---|---|---|']
    for d,s,rows in counts:
        for sid,j,m,end,used in rows:
            lines.append(f'|{d}|{s}|{SPLITS[sid]}|{DONORS[j]}|{m}|{end}|{used}|')
    lines+=['','[All episodes of the existing collection](E324/episodes.md) · [statistics](E331/statistics.json) · Fable limit [unverified]']
    assert len(jobs)==78
    write(D/'statistics.json',verdict=dec,stats=stats,counts=counts)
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
            print(k,len(bank['index']),bank['excluded'][:,4])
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
