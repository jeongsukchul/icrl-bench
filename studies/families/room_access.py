"""E337 paired feedback diagnostic with genuine first-divergence histories."""
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
import json
import room_spread as old

E='E337'
D=out(337)
PLAN=REPO/'research/protocols/20261222_room_access.md'
RULES=PLAN.read_text().split('## Inputs and design')[1].split('## Pre-registered verdict')[0].strip()
GPU=P/'access_room_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_room_337'
TASK={20:'Hard',40:'Room40'}
keys=list(itertools.product((40,20),SEEDS))
def model(d,s,m):return modeldir(83 if d==20 else 85,s)/(m+'Full.msgpack')
import hashlib
ES=2026125337
DONORS=('DPT','ASTEROID')
ARMS=[m+v for m in old.KINDS for v in (('Full','Policy') if m in DONORS else ('Full','Policy','Estimator'))]
BASE=[ARMS.index(m+'Full') for m in old.KINDS for _ in range(2 if m in DONORS else 3)]
eq=np.testing.assert_array_equal
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dst(d,s):return ROOT/'raw'/f'E337-{d}-{s}.npz'
def paths():return [dst(d,s) for d,s in keys]
def inputs(d,s):
    with np.load(ROOT/f'raw/E{56 if d==20 else 57}-42-DPT-ID.npz') as f:
        world=f['world']
    assert len(world)==d*d//5 and len(np.unique(world,axis=0))==len(world)
    rng=np.random.default_rng([ES,d])
    goals=rng.permutation(world).reshape(-1,2,2).astype('i')
    starts=np.zeros((2,len(goals),40,2),'i')
    starts[1]=rng.integers(d,size=starts[1].shape)
    return dict(dim=d,seed=s,eval_seed=ES,protocol=digest(PLAN),modelcode=digest(CODE),
        pairs=goals,starts=starts,**{k:np.frombuffer(model(d,s,k).read_bytes(),np.uint8) for k in old.FILES})
def meta():
    old.guard(True)
    fs=[PLAN,Path(__file__),CODE,GPU,Path(old.__file__),old.D/'manifest.json',P/'shape_publish.py',P/'public_options.py']
    for d,s in keys:
        fs.extend([inp(d,s),ROOT/f'raw/E{56 if d==20 else 57}-42-DPT-ID.npz'])
        for m in old.FILES:
            f=model(d,s,m)
            c=read(f.with_suffix('.json'))
            assert digest(f)==c['sha'] and c['protocol']==digest(old.SPEC)
            fs.extend((f,f.with_suffix('.json')))
        with np.load(inp(d,s)) as a:
            for k,v in inputs(d,s).items():eq(a[k],v)
    return dict(experiment_id=E,baseline=['DPT','ASTEROID','miss'],comparison_suite='room_access',
        comparison_variable='previous_attention',methods=ARMS,seeds=list(SEEDS),eval_seed=ES,noise_seed=2027400337,
        attempts=1,tags=[E,'icrl-comparison','darkroom-access'],training_budget='0 frozen E83 E85',
        evaluation_protocol='first hit pair, ID/OOD up to K40 H200/400 retained history',
        primary='Hard OOD DPT collector, Gaussian8Policy-Full stop response and novel move pp',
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
    if d==40:
        upload(src)
        args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu access_room_gpu.py '+src.name+' '+f.name+' '+sig+' a6000']
    else:args=[sys.executable,'-Bu',str(GPU),str(src),str(f),sig,'v100']
    with (ROOT/'logs'/f'E337-{d}-{s}.log').open('a') as fh:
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
    log(f'E337 {TASK[d]} s{s} first reward queries complete')
def checked(d,s):
    with np.load(dst(d,s)) as a,np.load(inp(d,s)) as b:
        assert a['signature']==digest(inp(d,s)) and a['dim']==d and a['seed']==s
        assert a['device'] in ((1,2,3) if d==40 else (0,1,2,4,5,6,7))
        for k in ('pairs','starts'):eq(a[k],b[k])
        g=a['pairs'];start=a['starts'];u=a['actions'];r=a['rewards'];v=a['prob'].astype(float)
        ix=a['index'];pos=a['pos'];lens=a['lengths'];q=a['query'];sha=a['tokens'].item()
        eq(a['local_start'],lens//(10*d)*(10*d))
        eps=np.random.default_rng([2027400337,d,s]).standard_normal((len(ix),16,8,2)).astype('f').repeat(2,0)
        assert a['noise'].item()==hashlib.sha256(eps.tobytes()).hexdigest()
    h=d*10;T=h*40;n=len(g)
    assert u.shape==(2,2*n,T) and r.shape==(*u.shape,2)
    assert v.shape==(len(ix),2,13,16,5) and np.isfinite(v).all() and v.min()>=0
    np.testing.assert_allclose(v.sum(-1),1,atol=1e-6,rtol=0)
    eq(v[:,:,:7],np.broadcast_to(v[:,:,:7,:1],v[:,:,:7].shape))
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
    err=float(np.max(np.abs(first-first[:,:,BASE]),initial=0))
    assert err<1e-4
    p=v.mean(3)
    use=lens>h
    b=(p[:,0]*np.asarray(novel)[:,None,:]).sum(-1)
    return ix[use],p[use,...,4],b[use],excluded,err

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
def verdict(q):
    a,b=q['A'],q['B']
    dec='on hold'
    if a['pairs']>=20 and None not in a['seeds']:
        if a['mean']>=7 and a['ci'][0]>0 and min(a['seeds'])>0 and b['ci'][0]>=-2:dec='supported'
        elif a['ci'][1]<7 or b['ci'][1]<-2:dec='rejected'
    return dec+' · hypothesis that on Hard OOD DPT collection, masking earlier episodes for the Gaussian8 policy achieves both a recovery of at least 7%p in reward response and a no-reward exploration loss within 2%p'
def finish():
    stats={};counts=[];jobs=[]
    table=['|Difficulty|Split|Collection|Method|No reward %|Reward %|Stop increase %p|Unvisited move %|Increase versus DPT %p|Versus ASTEROID %p|','|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    effects=['|Difficulty|Split|Collection|A·B versus Full|%p [95%]|Seeds 42·43·44|Unique pairs|Rows|','|---|---|---|---|---|---|---:|---:|']
    for d,case in TASK.items():
        data=[checked(d,s) for s in SEEDS]
        n=d*d//10
        boot=np.random.default_rng(2027390337+d).integers(n,size=(10000,n))
        stats[case]={}
        for s,(ix,stay,novel,ex,err) in zip(SEEDS,data):
            counts.append([d,s,ex,err])
            for j,m in enumerate(ARMS):
                row={'query':1}
                for h,donor in enumerate(DONORS):
                    for sid,sp in enumerate(SPLITS):
                        use=(ix[:,0]==h)&(ix[:,1]==sid)
                        prefix=f'{sp}/{donor}/'
                        row[prefix+'n']=int(use.sum())
                        if not use.any():continue
                        a,b=stay[use].mean(0);delta=b-a
                        vals=dict(miss=a[j],hit=b[j],response=delta[j],vs_dpt=delta[j]-delta[0],
                                  vs_asteroid=delta[j]-delta[2],novel=novel[use,j].mean())
                        row.update({prefix+k:float(v) for k,v in vals.items()})
                md,rows=package(E,'DarkRoom Access',case+('-ASTEROIDFull' if j==0 else '-DPTFull'),case+'-'+m,s,
                    [row],eval_seed=ES,K=40,H=10*d,history='retained',pairs_per_split=n,noise_seed=2027400337,rules=RULES)
                md['config'].update(comparison_suite='room_access',comparison_variable='previous_attention',
                                    training_budget='0 frozen E83 E85')
                jobs.append((md,rows))
        ids=np.concatenate([np.column_stack((q[0],np.full(len(q[0]),s))) for s,q in zip(SEEDS,data)])
        stay=np.concatenate([q[1] for q in data])*100
        novel=np.concatenate([q[2] for q in data])*100
        for sid,sp in enumerate(SPLITS):
            stats[case][sp]={}
            for h,donor in enumerate(DONORS):
                use=(ids[:,0]==h)&(ids[:,1]==sid)
                a,b=stay[use].mean(0)
                y=stay[use,1]-stay[use,0]
                delta=y.mean(0)
                z=novel[use].mean(0)
                result=stats[case][sp][donor]={}
                for j,m in enumerate(ARMS):
                    label=m+(' [mixed · includes heuristic]' if j!=BASE[j] else '')
                    table.append(f'|{case}|{sp}|{donor}|{label}|{a[j]:.5f}|{b[j]:.5f}|{delta[j]:+.5f}|{z[j]:.5f}|{delta[j]-delta[0]:+.5f}|{delta[j]-delta[2]:+.5f}|')
                    if BASE[j]==j:continue
                    result[m]={}
                    for endpoint,obs in [('A',y),('B',novel[use])]:
                        c=result[m][endpoint]=effect(obs[:,j]-obs[:,BASE[j]],ids[use],boot)
                        l,r=c['ci']
                        means=', '.join(f'{v:+.4f}' if v is not None else 'missing' for v in c['seeds'])
                        effects.append(f"|{case}|{sp}|{donor}|{label} {endpoint}|{c['mean']:+.4f} [{l:+.4f}, {r:+.4f}]|{means}|{c['pairs']}|{c['rows']}|")
    dec=verdict(stats['Hard']['OOD']['DPT']['Gaussian8Policy'])
    lines=['# E337 · DarkRoom earlier-episode access diagnostic','',dec,'',RULES,'',
           'Evaluation seed 2026125337. Paired diagnostic of next-action probabilities after path collection. A is the stop-response difference and B the unvisited-move difference (%p). 95% intervals are in units of goal pairs. Maximum probability difference of the first-episode null contrast '+str(max(c[-1] for c in counts)),
           '',*effects,'',*table,'','|Grid|Seed|Collection|Split|Undiscovered|Discovered at episode end|Mid first episode|Eligible|','|---|---|---|---|---|---|---|---|']
    for d,s,ex,err in counts:
        for h,sid,m,end,first,n in ex:lines.append(f'|{d}|{s}|{DONORS[h]}|{SPLITS[sid]}|{m}|{end}|{first}|{n}|')
    lines+=['','[Statistics](E337/statistics.json) · Fable limit [unverified]']
    assert len(jobs)==78
    write(D/'statistics.json',verdict=dec,stats=stats,counts=counts)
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
