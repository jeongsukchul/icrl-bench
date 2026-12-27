"""E332 paired feedback diagnostic with genuine first-divergence histories."""
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
import json
import room_spread as old

E='E332'
D=out(332)
PLAN=REPO/'research/protocols/20261222_room_twins.md'
RULES=PLAN.read_text().split('## 입력과 설계')[1].split('## 사전 판정')[0].strip()
GPU=P/'twins_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_room_332'
TASK=old.TASK
keys=old.keys
import hashlib
ES=2026125332
DONORS=('DPT','ASTEROID')
ARMS=old.KINDS
eq=np.testing.assert_array_equal
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dst(d,s):return ROOT/'raw'/f'E332-{d}-{s}.npz'
def paths():return [dst(d,s) for d,s in keys]
def inputs(d,s):
    bank=old.bank(d,s)
    rng=np.random.default_rng([ES,d])
    goals=rng.permutation(bank['world']).reshape(-1,2,2).astype('i')
    starts=np.zeros((2,len(goals),40,2),'i')
    starts[1]=rng.integers(d,size=starts[1].shape)
    return dict(dim=d,seed=s,eval_seed=ES,protocol=digest(PLAN),modelcode=digest(CODE),
        pairs=goals,starts=starts,**{k:bank[k] for k in old.FILES})
def meta():
    old.guard(True)
    fs=[PLAN,Path(__file__),CODE,GPU,Path(old.__file__),old.D/'manifest.json',P/'shape_publish.py',P/'public_options.py']
    for d,s in keys:
        fs.append(inp(d,s))
        with np.load(inp(d,s)) as a:
            for k,v in inputs(d,s).items():eq(a[k],v)
    return dict(experiment_id=E,baseline=['DPT','ASTEROID','miss'],comparison_suite='room_twins',
        comparison_variable='first_reward_response',methods=ARMS,seeds=list(SEEDS),eval_seed=ES,noise_seed=2027400332,
        attempts=1,tags=[E,'icrl-comparison','darkroom-twins'],training_budget='0 frozen E83 E84',
        evaluation_protocol='first hit pair, ID/OOD up to K40 H100/200 retained history',
        primary='Hard OOD DPT collector, ASTEROID-Gaussian8 hit minus miss stay pp',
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
        args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu twins_gpu.py '+src.name+' '+f.name+' '+sig+' a6000']
    else:args=[sys.executable,'-Bu',str(GPU),str(src),str(f),sig,'v100']
    with (ROOT/'logs'/f'E332-{d}-{s}.log').open('a') as fh:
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
    log(f'E332 {TASK[d]} s{s} first reward queries complete')
def checked(d,s):
    with np.load(dst(d,s)) as a,np.load(inp(d,s)) as b:
        assert a['signature']==digest(inp(d,s)) and a['dim']==d and a['seed']==s
        assert a['device'] in ((1,2,3) if d==20 else (0,1,2,4,5,6,7))
        for k in ('pairs','starts'):eq(a[k],b[k])
        g=a['pairs'];start=a['starts'];u=a['actions'];r=a['rewards'];v=a['prob'].astype(float)
        ix=a['index'];pos=a['pos'];lens=a['lengths'];q=a['query'];sha=a['tokens'].item()
    h=d*10;T=h*40;n=len(g)
    assert u.shape==(2,2*n,T) and r.shape==(*u.shape,2)
    assert v.shape==(len(ix),2,5,32,5) and np.isfinite(v).all() and v.min()>=0
    np.testing.assert_allclose(v.sum(-1),1,atol=1e-6,rtol=0)
    eq(v[:,:,:3],np.broadcast_to(v[:,:,:3,:1],v[:,:,:3].shape))
    assert u.min()>=-1 and u.max()<=4
    hasher=hashlib.sha256()
    count=0;excluded=[]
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
            excluded.append([donor,sid,int(miss.sum()),int(end.sum()),len(ids)])
            for k in ids:
                L=lengths[k];a=np.arange(L);w=matches[k,L-1].argmax()
                eq(ix[count],[donor,sid,k,w]);eq(lens[count],L);eq(pos[count],g[k,w])
                eq(q[count],np.float32([*(g[k,w]*2/(d-1)-1),L//h/40,L%h/h]))
                tokens=np.zeros((2,T,13),'f')
                tokens[:,:L,:12]=np.column_stack((pre[k,:L]*2/(d-1)-1,a//h/40,a%h/h,
                    np.eye(5)[actions[k,:L]],post[k,:L]*2/(d-1)-1,a%h==h-1))
                tokens[1,L-1,12]=1
                hasher.update(tokens.tobytes())
                count+=1
    assert count==len(ix) and hasher.hexdigest()==sha
    keep=((pos[:,None]+MOVES).clip(0,d-1)==pos[:,None]).all(-1)
    p=v.mean(3)
    return ix,(p*keep[:,None,None]).sum(3),p[...,4],excluded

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
    dec='보류'
    if q['pairs']>=20 and None not in q['seeds']:
        if q['mean']>=5 and q['ci'][0]>0 and min(q['seeds'])>0:dec='지지'
        elif q['ci'][1]<5:dec='기각'
    return dec+' · Hard OOD DPT 수집에서 보상에 따른 제자리 확률 증가가 ASTEROID에서 Gaussian8보다 5%p 이상 크다는 가설'
def finish():
    stats={};counts=[];jobs=[]
    table=['|난이도|분할|수집|방법|무보상 %|보상 %|증가 %p|정지 증가 %p|증가량 DPT 대비 %p|ASTEROID 대비 %p|','|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    effects=['|난이도|분할|수집|증가량 차이|%p [95%]|시드 42·43·44|고유 쌍|행|','|---|---|---|---|---|---|---:|---:|']
    for d,case in TASK.items():
        data=[checked(d,s) for s in SEEDS]
        n=d*d//10
        boot=np.random.default_rng(2027390332+d).integers(n,size=(10000,n))
        stats[case]={}
        for s,(ix,stay,stop,ex) in zip(SEEDS,data):
            counts.append([d,s,ex])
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
                                  vs_asteroid=delta[j]-delta[1],stop_response=np.diff(stop[use].mean(0),axis=0)[0,j])
                        row.update({prefix+k:float(v) for k,v in vals.items()})
                md,rows=package(E,'DarkRoom Twins',case+('-ASTEROID' if j==0 else '-DPT'),case+'-'+m,s,
                    [row],eval_seed=ES,K=40,H=10*d,history='retained',pairs_per_split=n,noise_seed=2027400332,rules=RULES)
                md['config'].update(comparison_suite='room_twins',comparison_variable='first_reward_response',
                                    training_budget='0 frozen E83 E84')
                jobs.append((md,rows))
        ids=np.concatenate([np.column_stack((q[0],np.full(len(q[0]),s))) for s,q in zip(SEEDS,data)])
        stay=np.concatenate([q[1] for q in data])*100
        stop=np.concatenate([q[2] for q in data])*100
        for sid,sp in enumerate(SPLITS):
            stats[case][sp]={}
            for h,donor in enumerate(DONORS):
                use=(ids[:,0]==h)&(ids[:,1]==sid)
                a,b=stay[use].mean(0)
                y=stay[use,1]-stay[use,0]
                delta=y.mean(0)
                z=(stop[use,1]-stop[use,0]).mean(0)
                result=stats[case][sp][donor]={}
                for j,m in enumerate(ARMS):
                    table.append(f'|{case}|{sp}|{donor}|{m}|{a[j]:.5f}|{b[j]:.5f}|{delta[j]:+.5f}|{z[j]:+.5f}|{delta[j]-delta[0]:+.5f}|{delta[j]-delta[1]:+.5f}|')
                for j in (0,2,3,4):
                    k='ASTEROID-'+ARMS[j]
                    c=result[k]=effect(y[:,1]-y[:,j],ids[use],boot)
                    l,r=c['ci']
                    means=', '.join(f'{m:+.4f}' if m is not None else '누락' for m in c['seeds'])
                    effects.append(f"|{case}|{sp}|{donor}|{k}|{c['mean']:+.4f} [{l:+.4f}, {r:+.4f}]|{means}|{c['pairs']}|{c['rows']}|")
    dec=verdict(stats['Hard']['OOD']['DPT']['ASTEROID-Gaussian8'])
    lines=['# E332 · DarkRoom 첫 보상 반응 대조','',dec,'',RULES,'',
           '진단용 경로 수집과 다음 행동 확률 비교다. Hard OOD DPT 수집이 주대조이며 95% 구간은 목표 쌍 단위다.',
           '',*effects,'',*table,'','|격자|시드|수집|분할|미발견|회차 끝 발견|적격|','|---|---|---|---|---|---|---|']
    for d,s,ex in counts:
        for h,sid,m,end,n in ex:lines.append(f'|{d}|{s}|{DONORS[h]}|{SPLITS[sid]}|{m}|{end}|{n}|')
    lines+=['','[통계](E332/statistics.json) · Fable 한도 [미확인]']
    assert len(jobs)==30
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
    log(E+' 검산과 발행 완료')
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
