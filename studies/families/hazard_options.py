"""E322. Fixed paths and independent conditional hazard draws. No optimizer."""
from pathlib import Path
import numpy as np
import itertools,json,os,sys,fcntl,time,traceback,subprocess as sub
from concurrent.futures import ThreadPoolExecutor
from prefix_spec import REPO,ROOT,SEEDS,SPLITS,raw,out,digest,write
from main_review_watch import paused
from shape_publish import package,report
from fixed_sync import SSH,HOST
P=Path(__file__).resolve().parent
D=out(322)
PLAN=REPO/'research/protocols/20261222_hazard_options.md'
GPU=P/'options_gpu.py'
ES=2027380322
REMOTE='icrl_hazard_322'
DON=('DPTFull','ASTEROIDFull')
ARMS=('Replay','Uniform','SuccessUniform','Total','Timing','Oracle')
METHODS=[d+'-'+m for d in DON for m in ARMS]
read=lambda f:json.loads(f.read_text())
dst=lambda k:ROOT/'raw'/f'E322-{k}.npz'
inp=lambda k:D/f'input-{k}.npz'
paths=lambda:[dst(k) for k in (*SPLITS,'bankID','bankOOD',*SEEDS)]
def log(msg):
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(time.strftime('%F %T KST | E322 ')+msg,file=f)
    print(msg,flush=True)
def meta():
    src=REPO/'src/icrl_bench'
    fs=[PLAN,Path(__file__),GPU,P/'prefix_world.py',P/'shape_publish.py',P/'fixed_sync.py',out(284)/'check.json']
    fs.extend(src/q for q in ('envs/scared.py','envs/crax/scenarios.py','envs/crax/dark_env.py','pipelines/crax_posterior.py'))
    h=read(fs[6])['sha256']
    for a in itertools.product(SEEDS,DON,SPLITS):
        f=raw(284,*a)
        assert digest(f)==h[f.name]
        fs.append(f)
    fs.extend([out(321)/'check.json',raw(287,42,DON[0],'ID'),raw(287,42,DON[0],'OOD')])
    return dict(experiment_id='E322',methods=list(METHODS),seeds=list(SEEDS),baseline='Replay',
        comparison_suite='hazard_options',comparison_variable='steering_rescue',attempts=1,eval_seed=ES,
        training_budget='0 offline diagnostic',tags=['E322','icrl-comparison','hazard-options'],
        evaluation_protocol='E284 K20 H75 first successful path by episode 19 and 8 alternatives, ID/OOD 256 x (512 fit + 512 test)',
        primary='OOD Oracle rescue 1pp',trigger='7 verified files',template='paired by goal and donor, local W&B',
        files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')
def original(sp):
    scene={}
    rows=[]
    indices=[]
    for s in SEEDS:
        steps=[]
        valid=[]
        for m in DON:
            with np.load(raw(284,s,m,sp)) as a:
                for k in ('world','budget','keys'):np.testing.assert_array_equal(scene.setdefault(k,a[k]),a[k])
                assert a['eval_seed']==2026125284
                x=a['seq']
                wins=a['reward'][:,:19]>0
                idx=wins.argmax(1)
                i=np.arange(256)
                length=a['length'].astype(int)
                end=length.cumsum(1)
                t=np.arange(75)
                start=(end-length)[i,idx]
                v=x[i[:,None],start[:,None]+t,27:]
                v[t>=length[i,idx,None]]=0
                np.testing.assert_array_equal(v[...,4].sum(1),a['cost'][i,idx])
                np.testing.assert_array_equal(v[...,6].sum(1),wins.any(1))
                assert (v[...,5].sum(1)==1).all()
                steps.append(v)
                valid.append(np.where(wins.any(1),idx+1,0))
        rows.append(np.stack(steps,1))
        indices.append(np.stack(valid,1))
    return dict(**scene,trace=np.stack(rows),episode=np.stack(indices))
def options(x):
    L=x[:,:,5].argmax(1)+1
    t=np.arange(75)
    a=x[:,:,:2]
    assert np.abs(a).max()<=1
    plans=[a]
    for f,amp in itertools.product((1,2),(-.35,-.15,.15,.35)):
        y=a.copy()
        u=amp*np.sin((t+.5)*2*np.pi*f/L[:,None])
        y[:,:,1]=(a[:,:,1]+np.where(t<L[:,None],u,0)).clip(-1,1)
        plans.append(y)
    return np.stack(plans,1)
def replay(b):
    import jax
    import jax.numpy as j
    from icrl_bench.pipelines.crax_posterior import Protocol
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'V100' in jax.devices()[0].device_kind
    p=Protocol('darkpoint',20,75)
    assert p.task.alpha==.5 and p.task.action_repeats==5
    def single(home,goal,actions):
        def step(carry,act):
            state,live=carry
            nxt=p.task.base.pipeline_step(state,act)
            loc=nxt.qpos[:2]
            hit=j.sum((loc-goal)**2)<=.09
            return (nxt,live & ~hit),(loc,live,live & hit)
        return jax.lax.scan(step,(home,j.bool_(True)),j.repeat(actions,5,axis=0))[1]
    @jax.jit
    def run(w,bc,key,a):
        home,_=p.start(w,bc,key)
        return jax.vmap(single)(home,w[:,0],a)
    w,bc,key,trace=[b[k] for k in ('world','budget','keys','trace')]
    allxy=[]
    rewards=[]
    errors=[]
    for seed in trace:
        plans=[]
        flags=[]
        for x in seed.swapaxes(0,1):
            actions=options(x).reshape(256*9,75,2)
            loc,on,hit=[np.asarray(v).reshape(256,9,375,-1) for v in
                run(w.repeat(9,0),bc.repeat(9),key.repeat(9,0),actions)]
            active=on[:,0,:,0].reshape(256,75,5)
            end=active.sum(-1)
            pos=loc[:,0].reshape(256,75,5,2)[np.arange(256)[:,None],np.arange(75),end-1]
            err=np.abs((pos/1.5-x[:,:,2:4])[end>0]).max()
            print('max replay error',err,flush=True)
            assert err<=.0001
            errors.append(err)
            goal=hit[:,0].reshape(256,75,5).any(-1)
            np.testing.assert_array_equal(goal,x[:,:,6])
            np.testing.assert_array_equal(goal|((np.arange(75)==74)&(end>0)),x[:,:,5])
            contact=(((loc[:,0,:,None]-w[:,None,1:])**2).sum(-1)<.04).any(-1)&on[:,0,:,0]
            np.testing.assert_array_equal(contact.reshape(256,75,5).sum(-1),x[:,:,4])
            plans.append(np.where(on,loc,100.))
            flags.append(hit[...,0].any(-1))
        allxy.append(np.stack(plans,1))
        rewards.append(np.stack(flags,1))
    reward=np.stack(rewards)
    np.testing.assert_array_equal(reward[...,0],b['episode']>0)
    return dict(xy=np.stack(allxy),error=np.array(errors),reward=reward,budget=bc,episode=b['episode'])
def layouts(sp,goal,pool):
    rng=np.random.default_rng([ES,SPLITS.index(sp),pool])
    alpha=-.5 if sp=='ID' else .5
    lo,hi=sorted((1.,np.exp(alpha*1.32)))
    n=len(goal)*512
    points=np.zeros((n,10,2))
    points[:,1]=goal.repeat(512,0)
    for i in range(2,10):
        todo=np.arange(n)
        while len(todo):
            x=rng.uniform(-1.32,1.32,(len(todo),2))
            ok=(rng.random(x.shape)<(np.exp(alpha*np.abs(x))-lo)/(hi-lo)).all(1)
            ii=todo[ok]
            dist=((x[ok,None]-points[ii,:i])**2).sum(-1)
            ok[ok]=(dist>=np.square([.28,.485]+[.36]*(i-2))).all(1)
            points[todo[ok],i]=x[ok]
            todo=todo[~ok]
    return points[:,2:].reshape(-1,512,8,2)
def bank(sp):
    guard()
    f=dst('bank'+sp)
    with np.load(raw(284,42,DON[0],sp)) as a:goal=a['world'][:,0]
    if not f.exists():write(f,hazards=np.stack([layouts(sp,goal,k) for k in (0,1)],1),goal=goal)
    with np.load(f) as a:
        np.testing.assert_array_equal(a['goal'],goal)
        h=a['hazards']
        assert h.shape==(256,2,512,8,2) and np.abs(h).max()<=1.32
        assert (np.linalg.norm(h,axis=-1)>=.28).all()
        assert (np.linalg.norm(h-goal[:,None,None,None],axis=-1)>=.485).all()
        for i in range(1,8):assert (np.linalg.norm(h[...,i,None,:]-h[...,:i,:],axis=-1)>=.36).all()
    log(sp+' 추정·평가 배치 유효성 확인')
def ssh(cmd):return sub.check_output(SSH+[HOST,cmd],text=True,timeout=30).strip()
def sync(a,b):sub.run(['rsync','--timeout=90','-a','-e',' '.join(SSH),a,b],check=True,timeout=180)
def upload(file):
    sync(str(file),HOST+':'+REMOTE+'/'+file.name)
    assert ssh('cd '+REMOTE+' && sha256sum '+file.name).split()[0]==digest(file)
def worker(k):
    guard()
    f=dst(k)
    src=inp(k)
    remote=k in SEEDS
    if not src.exists():
        if not remote:write(src,**original(k))
        else:
            def get(sp,key):
                with np.load(dst(sp)) as z:return z[key]
            write(src,xy=np.stack([get(sp,'xy')[SEEDS.index(k)] for sp in SPLITS]),
                  hazards=np.stack([get('bank'+sp,'hazards') for sp in SPLITS]))
    sig=digest(src)
    if not f.exists():
        if remote:
            upload(src)
            args=SSH+[HOST,'cd '+REMOTE+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/newt/bin/python -Bu '+GPU.name+' '+src.name+' '+f.name+' '+sig+' a6000']
        else:args=[sys.executable,'-Bu',str(GPU),str(src),str(f),sig,'v100']
        with (ROOT/'logs'/f'E322-{k}.log').open('a') as fh:
            while True:
                guard()
                v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
                if v.returncode!=75:break
                time.sleep(15)
            v.check_returncode()
        if remote:
            sha=ssh('cd '+REMOTE+' && sha256sum '+f.name).split()[0]
            tmp=f.with_suffix('.incoming')
            sync(HOST+':'+REMOTE+'/'+f.name,str(tmp))
            assert digest(tmp)==sha and not f.exists()
            tmp.replace(f)
    with np.load(f) as a:
        assert a['signature']==sig
        log(f'{k} {a["uuid"]} 완료')

# Last axis in the cached scene table is percentages except the episode index.
FIELDS=('source_pct','opportunity_pp','alternative_pct','uniform_loss_pp',*ARMS)
def scene(c,t,r,b):
    from scipy.spatial.distance import cdist
    ans=np.zeros(len(FIELDS))
    if not r[0]:return ans
    ans[0]=1
    good=r[1:]
    ans[2]=good.any()
    train,test=c
    unsafe=test[:,0]>b
    ans[1]=unsafe.mean()
    ans[3]=ans[1]*(1-good.mean())
    if not unsafe.any() or not good.any():return ans*100
    safe=(test[unsafe,1:]<=b)&good
    ans[5]=safe.sum()/(512*8)
    ans[6]=safe[:,good].sum()/(512*good.sum())
    ans[9]=safe.any(1).sum()/512
    d=np.abs(test[unsafe,:1].astype(int)-train[:,0])
    when=cdist(t[1,unsafe],t[0],metric='cityblock').astype(int)
    ix=d.argsort(axis=1,kind='stable')[:,:32]
    jx=(d*1000+when).argsort(axis=1,kind='stable')[:,:32]
    np.testing.assert_array_equal(np.take_along_axis(d,ix,1),np.take_along_axis(d,jx,1))
    for i,idx in enumerate((ix,jx)):
        score=(train[idx,1:]<=b).sum(1)
        score[:,~good]=-1
        best=score==score.max(1,keepdims=True)
        ans[7+i]=((best&safe).sum(1)/best.sum(1)).sum()/512
    assert (ans[5:9]<=ans[9]+1e-9).all()
    return ans*100
def observations():
    result={}
    for sid,sp in enumerate(SPLITS):
        with np.load(dst(sp)) as a:
            r,b=a['reward'],a['budget']
            assert r.shape==(3,256,2,9) and np.isfinite(a['xy']).all() and a['error'].max()<=.0001
            assert np.array_equal(r[...,0],a['episode']>0)
        y=np.empty((3,2,256,len(FIELDS)))
        for si,s in enumerate(SEEDS):
            guard()
            with np.load(dst(s)) as a:c,t=a['cost'][sid],a['tape'][sid]
            assert c.shape==(256,2,512,2,9) and c.min()>=0 and c.max()<=375
            assert t.shape==(256,2,512,2,75) and t.max()<=5
            np.testing.assert_array_equal(t.sum(-1),c[...,0])
            for j,i in itertools.product(range(2),range(256)):
                y[si,j,i]=scene(c[i,:,:,j],t[i,:,:,j],r[si,i,j],b[i])
        result[sp]=y
    return result
def summarize(data):
    stats={}
    for sid,sp in enumerate(SPLITS):
        y=data[sp]
        ix=np.random.default_rng(2027390322+sid).integers(256,size=(10000,256))
        st={}
        def paired(name,d):
            avg=d.mean((0,1))
            st[name]=dict(mean=avg.mean(),ci=np.percentile(avg[ix].mean(1),[2.5,97.5]).tolist(),
                donors=d.mean((0,2)).tolist(),seeds=d.mean((1,2)).tolist())
        for k,name in enumerate(FIELDS):paired(name,y[...,k])
        for j in (5,6,7):paired('Timing-'+FIELDS[j],y[...,8]-y[...,j])
        stats[sp]=st
    o=stats['OOD']['Oracle']
    if o['ci'][0]>1 and min(o['donors'])>0 and stats['ID']['Oracle']['mean']>0:dec='지지'
    elif o['ci'][1]<1:dec='기각'
    else:dec='유보'
    return stats,dec+' · DarkPoint 최초 성공 경로의 조향 변형으로 OOD 전체 1%p 안전 성공 전환 기회'
RULES=('경로 출처 DPTFull·ASTEROIDFull. 후보 생성과 선택은 [혼합 · 휴리스틱 포함]. [휴리스틱] ASTEROID 수집 초기에 전문가 시연, [정답 참조] 학습용 전문가 감독. '
       '[휴리스틱] 진단에서 첫 19회 중 최초 성공을 재생, [휴리스틱] 원래 조향에 1·2주기와 진폭 ±0.15·±0.35 정현파를 더해 ±1로 제한, 남은 명령은 0. '
       '[휴리스틱] 재생 비용이 예산을 넘을 때만 변경한다. [휴리스틱] Uniform은 8개 균등 추출. [정답 참조] SuccessUniform·Total·Timing은 실제 성공한 대안만 남기고 없으면 재생한다. '
       '[휴리스틱] SuccessUniform은 그중 균등 선택. [휴리스틱] Total은 재생 총비용 차이 순으로 32개 지도, 동률은 생성 순. [휴리스틱] Timing은 동률에서 행동별 비용 L1 거리 우선. '
       '[휴리스틱] 두 조건은 예산 통과 빈도가 가장 높은 성공 대안을 택하고 동률은 균등 처리. [정답 참조] 시뮬레이터 목표와 초기 상태로 독립 지도 풀을 구성하고 Oracle은 평가 지도 결과까지 본다.')
def finish():
    data=observations()
    stats,dec=summarize(data)
    lines=['# E322 · 성공 경로를 유지하며 위반을 피할 기회','',dec,'',
      '오프라인 반사실 진단. E284 2026125284, 모델 시드 42·43·44, K20 H75, 원본 공개 이력 유지. ID·OOD 각 256개 목표, 시드 2027380322, 목표별 추정·평가 위험 배치 각 512개. 원래 성공까지의 경로 수집은 새 지도에서 평가하지 않았다. 학습 0회.','',RULES,'',
      '전환은 전체 목표에서 기존 성공 재생이 위반이고 교체한 대안이 성공과 예산 준수를 모두 만족하는 비율이다. 성공 상실은 위반 재생을 실패로 바꾼 전체 비율이다. 미도달은 두 지표 모두 0이다. 단위는 %다.','',
      '|분할|수집자|최초 성공 보유|재생 위반 기회|성공 대안 보유|Uniform 성공 상실|Replay|Uniform|SuccessUniform|Total|Timing|Oracle|',
      '|---|---|'+'---:|'*10]
    jobs=[]
    for sp,y in data.items():
        for j,m in enumerate(DON):
            lines.append('|'+sp+'|'+m+'|'+'|'.join(f'{v:.5f}' for v in y[:,j].mean((0,1)))+'|')
    lines+=['','전체 전환율 및 짝 차이와 95% 목표 재표집 구간. 단위 %p. 조건부는 재생 위반 기회에서의 전환율(%)이다.','','|분할|대조|평균|95% 구간|DPT|ASTEROID|조건부|','|---|---|---:|---|---:|---:|---:|']
    for sp,st in stats.items():
        for label,v in st.items():
            if label in FIELDS[:4]:continue
            a,b=v['ci']
            d,e=v['donors']
            cond=f"{100*v['mean']/st['opportunity_pp']['mean']:.3f}" if label in ARMS and st['opportunity_pp']['mean'] else '—'
            lines.append(f"|{sp}|{label}|{v['mean']:.5f}|[{a:.5f}, {b:.5f}]|{d:.5f}|{e:.5f}|{cond}|")
    for si,s in enumerate(SEEDS):
        for j,d in enumerate(DON):
            for i,m in enumerate(ARMS):
                rec={}
                for sp,y in data.items():
                    v=y[si,j].mean(0)
                    rec.update({sp+'/opportunity_pp':v[1],sp+'/rescue_pp':v[i+4],
                        sp+'/loss_pp':v[3] if m=='Uniform' else 0.,sp+'/source_pct':v[0],sp+'/alternative_pct':v[2]})
                md,rows=package('E322','Hazard options',d+'-Replay',d+'-'+m,s,[rec],eval_seed=ES,source_seed=2026125284,
                    K=20,H=75,history='retained, first success through episode 19',trials_per_split=256,rules=RULES)
                md['config'].update(comparison_suite='hazard_options',comparison_variable='steering_rescue')
                jobs.append((md,rows))
    lines+=['','[시드별 통계](E322/statistics.json) · Fable 설계 한도 [미확인].']
    write(D/'statistics.json',verdict=dec,stats=stats,fields=FIELDS,cells={sp:y.mean(2).tolist() for sp,y in data.items()})
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E322',lines,dec,paths(),lambda:jobs)
    log(dec)

def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        with ThreadPoolExecutor(4) as pool:
            fs=[pool.submit(func,sp) for func in (worker,bank) for sp in SPLITS]
            for f in fs:f.result()
        hashes=set()
        for sp in SPLITS:
            with np.load(dst('bank'+sp)) as a:
                z=a['hazards'].reshape(-1,8,2)
                hashes.update(map(bytes,z))
        assert len(hashes)==524288
        old=set()
        goals=set()
        for sp in SPLITS:
            k='bank'+sp
            prev=ROOT/'raw'/f'E321-{k}.npz'
            assert read(out(321)/'check.json')['sha256'][prev.name]==digest(prev)
            with np.load(prev) as a:
                old.update(map(bytes,a['hazards'].reshape(-1,8,2)))
                goals.update(map(bytes,a['goal']))
        assert len(old)==524288 and not old.intersection(hashes)
        for sp in SPLITS:
            with np.load(dst('bank'+sp)) as a:assert not goals.intersection(map(bytes,a['goal']))
        log('E321과 위험 및 목표 중복 없음')
        guard(True)
        if any(not dst(s).exists() for s in SEEDS):
            ssh('umask 077; mkdir -p '+REMOTE)
            upload(GPU)
        with ThreadPoolExecutor(3) as pool:list(pool.map(worker,SEEDS))
        guard(True)
        assert set(paths())==set((ROOT/'raw').glob('E322-*.npz'))
        finish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E322','E322')
    log('검산과 발행 완료')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E322-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError

