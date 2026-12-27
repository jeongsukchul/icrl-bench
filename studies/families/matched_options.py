"""E325. Fixed paths and independent conditional hazard draws. No optimizer."""
from pathlib import Path
import numpy as np
import itertools,json,os,sys,fcntl,time,traceback,subprocess as sub
from concurrent.futures import ThreadPoolExecutor
from prefix_spec import REPO,ROOT,SEEDS,SPLITS,raw,out,digest,write
from main_review_watch import paused
from shape_publish import package,report
from fixed_sync import SSH,HOST
from hazard_options import DON,options
from prefix_spec import modeldir,SPEC
P=Path(__file__).resolve().parent
D=out(325)
PLAN=REPO/'research/protocols/20261222_matched_options.md'
GPU=P/'matched_gpu.py'
ES=2026125325
REMOTE='icrl_hazard_325'
ARMS=('Replay','Uniform','Multi','PairedMulti','PairedPoint','Point','Oracle')
read=lambda f:json.loads(f.read_text())
dst=lambda k:ROOT/'raw'/f'E325-{k}.npz'
inp=lambda k:D/f'input-{k}.npz'
paths=lambda:[dst(k) for k in (*SPLITS,*SEEDS)]+[raw(325,s,m,sp) for s,m,sp in itertools.product(SEEDS,DON,SPLITS)]
def log(msg):
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(time.strftime('%F %T KST | E325 ')+msg,file=f)
    print(msg,flush=True)
def meta():
    src=REPO/'src/icrl_bench'
    fs=[PLAN,Path(__file__),GPU,SPEC]
    fs.extend(P/(q+'.py') for q in ('prefix_world','prefix_model','prefix_run','shape_publish','fixed_sync','hazard_options','prefix_spec'))
    fs.extend(src/q for q in ('envs/scared.py','envs/crax/scenarios.py','envs/crax/dark_env.py','pipelines/crax_posterior.py'))
    for s,m in itertools.product(SEEDS,DON):
        f=modeldir(80,s)/(m+'.msgpack')
        assert read(f.with_suffix('.json'))['sha']==digest(f)
        fs.extend((f,f.with_suffix('.json')))
    for e,sp in itertools.product((284,287,323),SPLITS):fs.append(raw(e,42,DON[0],sp))
    return dict(experiment_id='E325',methods=list(DON)+[m+'-'+a for m in DON for a in ARMS],seeds=list(SEEDS),baseline='Replay',
        comparison_suite='matched_options',comparison_variable='matched_switch',attempts=1,eval_seed=ES,
        training_budget='0 frozen E80',tags=['E325','icrl-comparison','matched-options'],
        evaluation_protocol='new K20 H75 histories and independent conditional hazard diagnostics, ID/OOD 256 x 512',
        primary='OOD PairedMulti-PairedPoint loss upper < -0.1pp and rescue lower > -0.1pp',trigger='17 verified files',template='paired diagnostics and collector curves, local W&B',
        files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')
def verify(f,sp,s,m):
    with np.load(f) as z:
        assert z['protocol']==digest(PLAN) and z['seed']==s and z['split']==sp and z['method']==m and z['eval_seed']==ES
        x=z['tok']
        assert x.shape==(256,20,75,34) and np.isfinite(x).all()
        n=z['length']
        assert ((n>=1)&(n<=75)).all()
        np.testing.assert_array_equal(x[:,:,:,31].sum(2),z['cost'])
        np.testing.assert_array_equal(x[:,:,:,33].sum(2),z['reward'])
        np.testing.assert_array_equal(x[:,:,:,32].argmax(2)+1,n)
        assert (x[:,:,:,32].sum(2)==1).all() and (n[z['reward']==0]==75).all()
        assert np.allclose(x[:,:,0,24],z['budget'][:,None]/50,atol=1e-6)
        assert np.allclose(x[:,:,0,3:12],x[:,:1,0,3:12])
def collect(sp):
    import jax
    import jax.numpy as j
    from prefix_run import load_model
    from prefix_world import Game
    from prefix_model import Agent
    from icrl_bench.pipelines.crax_posterior import Protocol
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'V100' in jax.devices()[0].device_kind
    g=Game.__new__(Game)
    g.e,g.n,g.k,g.h,g.paper,g.dp=80,256,20,75,False,Protocol('darkpoint',20,75)
    sid=SPLITS.index(sp)
    w,b,key=map(np.asarray,g.dp.scenarios(ES,11+sid,256,sp))
    g.sets={sp:dict(world=w,budget=b,keys=key)}
    ag=Agent('DPT',18,2,True,1500)
    ag.cross_tape=True
    run=g.make_roll(ag,False)
    for s,m in itertools.product(SEEDS,DON):
        guard()
        f=raw(325,s,m,sp)
        if not f.exists():
            r,c,hit,n,actions,x=run(load_model(modeldir(80,s)/(m+'.msgpack')),sp,np.arange(256),20,0,ES+sid)
            tmp=D/(f.name+'.part.npz')
            write(tmp,**g.sets[sp],reward=r,cost=c,length=n,tok=x,eval_seed=ES,protocol=digest(PLAN),seed=s,method=m,split=sp)
            verify(tmp,sp,s,m)
            tmp.replace(f)
            log(f'{sp} s{s} {m} 새 공개 이력 검산')
        verify(f,sp,s,m)
    xyz=[]
    tape=[]
    refs=[]
    episodes=[]
    base=g.dp.task.base
    def one(angle,commands):
        q=base.sys.qpos0.at[2].set(angle)
        state=base.pipeline_init(q,j.zeros(base.sys.nv))
        def step(st,a):
            nxt=base.pipeline_step(st,a)
            return nxt,nxt.qpos[:2]
        return jax.lax.scan(step,state,j.repeat(commands,5,axis=0))[1]
    predict=jax.jit(jax.vmap(one))
    errs=[]
    for s,m in itertools.product(SEEDS,DON):
        guard()
        with np.load(raw(325,s,m,sp)) as z:
            for field in g.sets[sp]:np.testing.assert_array_equal(z[field],g.sets[sp][field])
            wins=z['reward'][:,:19]>0
            t=wins.argmax(1)
            x=z['tok'][np.arange(256),t]
        episodes.append(np.where(wins.any(1),t+1,0))
        refs.append(x)
        actions=options(x[...,27:])
        # Recover the initial uniform float lattice from public sin/cos only.
        unit=float(np.float32(np.pi))/4194304
        angle=np.arctan2(x[:,0,6].astype(float),x[:,0,3].astype(float))
        yaw=((np.rint(angle/unit)+4194304)*unit).astype(np.float32)-np.float32(np.pi)
        # Validation only, never used to construct a forecast.
        ref=jax.jit(jax.vmap(lambda k:jax.random.uniform(jax.random.fold_in(k,19),(),minval=-j.pi,maxval=j.pi)))(key)
        np.testing.assert_array_equal(yaw,np.asarray(ref))
        path=np.asarray(predict(yaw.repeat(9),actions.reshape(-1,75,2))).reshape(256,9,375,2)
        assert np.isfinite(path).all()
        # No goal or stop in predictor. Only the validator sees the true geometry.
        hit=(((path[:,0]-w[:,None,0])**2).sum(-1)<=.09)
        end=np.where(hit.any(-1),hit.argmax(-1)+1,375)
        t5=np.arange(375)[None,:]<end[:,None]
        idx=np.minimum(np.arange(1,76)*5,end[:,None])-1
        pos=path[np.arange(256)[:,None],0,idx]
        valid=np.arange(75)[None,:]*5<end[:,None]
        err=np.abs((pos/1.5-x[:,:,29:31])[valid]).max()
        errs.append(err)
        print('replay',s,m,err,flush=True)
        assert err<=1e-4
        np.testing.assert_array_equal(hit.any(-1),wins.any(1))
        np.testing.assert_array_equal(valid.sum(1),x[:,:,32].argmax(1)+1)
        cf=(((path[:,0,:,None]-w[:,None,1:])**2).sum(-1)<.04).any(-1)&t5
        np.testing.assert_array_equal(cf.reshape(256,75,5).sum(-1),x[:,:,31])
        xyz.append(path)
        tape.append(end)
    def pack(xs):
        a=np.stack(xs)
        return a.reshape(3,2,*a.shape[1:]).swapaxes(1,2)
    return dict(xy=pack(xyz),end=pack(tape),trace=pack(refs),episode=pack(episodes),budget=b,goal=w[:,0],error=np.array(errs))
def layouts(goal,alpha,seed):
    rng=np.random.default_rng(seed)
    lo,hi=sorted((1.,np.exp(alpha*1.32)))
    n=len(goal)
    points=np.zeros((n,10,2))
    points[:,1]=goal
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
    return points[:,2:].reshape(-1,8,2)
def goals(x,s,m,i,track,stop):
    from scipy.spatial import cKDTree
    rng=np.random.default_rng([2027381325,s,m,i])
    n=x[:,32].argmax()+1
    xy=x[:n,29:31]*1.5
    if not x[:,33].any():return np.tile([.75,.75],(512,1)),False
    theta=rng.uniform(0,2*np.pi,16384)
    v=xy[-1]+.30*np.sqrt(rng.random((16384,1)))*np.stack([np.cos(theta),np.sin(theta)],1)
    ok=(np.abs(v)<=1.195).all(1)&(np.linalg.norm(v,axis=1)>=.405)
    ok&=np.linalg.norm(v-track[stop-1],axis=1)<=.30
    if stop>1:
        # A hit at any earlier physics tick would have ended the trial.
        ok&=np.linalg.norm(v-track[stop-2],axis=1)>.30
        idx=np.flatnonzero(ok)
        ok[idx]&=cKDTree(track[:stop-1]).query(v[idx])[0]>.30
    if not ok.any():return np.tile([.75,.75],(512,1)),False
    return v[rng.choice(np.flatnonzero(ok),512)],True
def build(k):
    if k in SPLITS:return dict(split=k)
    result=[]
    for sid,sp in enumerate(SPLITS):
        with np.load(dst(sp)) as a:
            i=SEEDS.index(k)
            xy,x,goal=a['xy'][i],a['trace'][i],a['goal']
            orig_end=a['end'][i]
        l=x[:,:,:,32].argmax(2)
        ii,jj=np.indices((256,2))
        loc=xy[ii,jj,0].reshape(256,2,75,5,2)[ii,jj,l]
        end=5*l+np.linalg.norm(loc-x[ii,jj,l,29:31][:,:,None]*1.5,axis=-1).argmin(-1)+1
        # endpoint ambiguity only possible on an immobile unsuccessful path
        won=x[...,33].sum(-1)>0
        assert np.array_equal(end[won],orig_end[won])
        preds=[]
        usable=[]
        for j in (0,1):
            g,u=zip(*(goals(x[n,j],k,j,n,xy[n,j,0],end[n,j]) for n in range(256)))
            preds.append(np.stack(g))
            usable.append(u)
        est=np.stack(preds,1)
        # infer number of valid substeps from the observed end position
        est_h=layouts(est.reshape(-1,2),-.5,[2027381325,k,5])
        ref_h=layouts(goal.repeat(512,0),-.5 if not sid else .5,[2027380325,sid])
        result.append(dict(xy=xy,estimate=est,fit=est_h.reshape(256,2,512,8,2),valid=np.array(usable).T,
                           truth=goal,test=ref_h.reshape(256,512,8,2),end=np.where(won,end,375)))
    return {name:np.stack([d[name] for d in result]) for name in result[0]}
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
    if not src.exists():write(src,**build(k))
    sig=digest(src)
    if not f.exists():
        if remote:
            upload(src)
            args=SSH+[HOST,'cd '+REMOTE+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/newt/bin/python -Bu '+GPU.name+' '+src.name+' '+f.name+' '+sig+' a6000']
        else:args=[sys.executable,'-Bu',str(GPU),str(src),str(f),sig,'v100']
        with (ROOT/'logs'/f'E325-{k}.log').open('a') as fh:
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

def choices(fit,obs,b):
    from scipy.spatial.distance import cdist
    t=fit['fittape']
    gap=np.abs(obs.sum(1,dtype=int)[:,None]-t.sum(1,dtype=int))
    total=gap.argsort(1,kind='stable')[:,:32]
    timing=(gap*1000+cdist(obs,t,'cityblock')).argsort(1,kind='stable')[:,:32]
    np.testing.assert_array_equal(np.take_along_axis(gap,total,1),np.take_along_axis(gap,timing,1))
    picks=[]
    for tag in ('fit','mean'):
        reach=fit[tag+'hit'][:,1:]
        ok=reach&(fit[tag+'cost'][:,1:]<=b)
        scores=ok[timing].sum(1)
        scores[:,reach.mean(0)<.9]=0
        mask=(scores>0)&(scores==scores.max(1,keepdims=True))
        picks.append(mask/np.maximum(1,mask.sum(1,keepdims=True)))
    multi,point=picks
    common=(multi.any(1)&point.any(1))[:,None]
    return multi,multi*common,point*common,point

def scene(z,b,won):
    out=np.zeros((len(ARMS),3))
    if not won:return out
    assert z['testhit'][0,0]
    unsafe=z['testcost'][:,0]>b
    if not unsafe.any():return out
    hit=z['testhit'][0,1:]
    safe=hit&(z['testcost'][unsafe,1:]<=b)
    out[1]=safe.sum()/8,len(safe)*(1-hit.mean()),len(safe)
    out[-1]=safe.any(1).sum(),0,safe.any(1).sum()
    if z['valid']:
        fit={k:v for k,v in z.items() if k.startswith(('fit','mean'))}
        for i,p in enumerate(choices(fit,z['testtape'][unsafe],b),2):
            out[i]=(safe*p).sum(),((~hit)*p).sum(),p.sum()
    assert (out[:,0]<=out[-1,0]+1e-8).all()
    return out*100/512
def results():
    y=np.zeros((2,3,2,256,len(ARMS),3))
    for si,s in enumerate(SEEDS):
        with np.load(dst(s)) as a:
            assert a['signature']==digest(inp(s))
            z={k:a[k] for k in a.files if k.startswith(('fit','mean','test','valid'))}
            for tag in ('fit','test'):
                np.testing.assert_array_equal(z[tag+'tape'].sum(-1),z[tag+'cost'][...,0])
        for sid,sp in enumerate(SPLITS):
            with np.load(dst(sp)) as a:ep,b=a['episode'][si],a['budget']
            for j,i in itertools.product(range(2),range(256)):
                y[sid,si,j,i]=scene({k:v[sid,i,j] for k,v in z.items()},b[i],ep[i,j]>0)
    return y
def summarize(y):
    stats={}
    for sid,sp in enumerate(SPLITS):
        ix=np.random.default_rng(2027390325+sid).integers(256,size=(10000,256))
        st={}
        def calc(a):
            return dict(mean=a.mean(),ci=np.percentile(a.mean((0,1))[ix].mean(1),[2.5,97.5]).tolist(),donors=a.mean((0,2)).tolist(),seeds=a.mean((1,2)).tolist())
        labels=list(ARMS)+['PairedMulti-PairedPoint','Multi-Point']
        for lab in labels:
            a=y[sid,:,:,:,ARMS.index(lab.split('-')[-1]),:]
            if '-' in lab:a=y[sid,:,:,:,ARMS.index(lab.split('-')[0]),:]-a
            st[lab]=[calc(a[...,i]) for i in range(3)]
        stats[sp]=st
    np.testing.assert_allclose(y[...,3,2],y[...,4,2],rtol=0,atol=1e-10)
    r,l,_=stats['OOD']['PairedMulti-PairedPoint']
    if stats['OOD']['PairedMulti'][2]['mean']<1:v='보류'
    elif l['ci'][1]<-.1 and r['ci'][0]>-.1 and max(l['donors'])<0 and stats['ID']['PairedMulti-PairedPoint'][1]['mean']<0:v='지지'
    elif l['ci'][0]>-.1 or r['ci'][1]<-.1:v='기각'
    else:v='보류'
    return stats,v+' · DarkPoint 동일 교체에서 여러 목표 표본이 OOD 성공 상실을 0.10%p 넘게 줄이며 안전 성공 전환 감소를 0.10%p 미만으로 제한한다는 가설'
RULES=('후보 선택 [혼합 · 휴리스틱 포함]. [휴리스틱] ASTEROID 학습 초기 전문가 시연. [정답 참조] 원학습 전문가 감독. '
'[휴리스틱] 19회 내 최초 성공 조향에 ±0.15·±0.35의 1·2주기 정현파를 더해 ±1 제한 후 명령을 0으로 채운다. [휴리스틱] 공개 초기 방향을 23비트 각도 격자로 복원한 뒤 알려진 물리로 목표 종료 없이 경로를 예측한다. '
'[휴리스틱] 공개 성공 종점 원판에서 16384개 목표 중 경계·원점 이격과 공개 종점에 최근접인 성공 물리 시점의 첫 도달 조건을 만족한 후보를 512번 복원추출, 비면 재생. [휴리스틱] 학습 분포로 위험 8개 표집. '
'[휴리스틱] 재생이 예산을 초과할 때만 교체. [휴리스틱] Uniform은 8개 균등. [휴리스틱] 총비용 근접 32개로 제한하고 동률이면 행동별 비용 L1 오차 및 생성 순으로 정렬. '
'[휴리스틱] 도달률 90% 이상만 허용, [휴리스틱] 32개에서 안전 성공 빈도 최대, 동률 균등, 점수 0이면 재생. [휴리스틱] Point는 Multi에서 목표만 표본 평균으로 고정. [휴리스틱] PairedMulti·PairedPoint는 두 방법 모두 변경을 제안한 경우에만 각자의 선택을 실행. '
'[정답 참조] 평가용 실제 목표와 시험 지도는 채점용이고 Oracle만 실제 결과로 선택한다.')
def curves(jobs):
    names=('reward','cost','violation','cumulative_return','cumulative_cost','mean_cost','episode_violation')
    header='|분할|방법|시드|회차|Return|Cost|위반율|누적 Return|누적 Cost|평균 Cost|누적 회차 위반율|'
    out=['# E325 · 이력 수집 정책 전 회차','',RULES,'','위반율은 0~1 비율. 차이는 같은 과제의 DPTFull−ASTEROIDFull이다.','',''+header,'|---|'+'---|'*10]
    short=['','동결 정책의 원본 주행 K20 H75, 이력 유지. 후보 선택 결과는 아래 표에 포함하지 않는다. 위반율은 0~1이다.','',header,'|---|'+'---|'*10]
    for s in SEEDS:
        rows=[ [dict(episode=t+1) for t in range(20)] for _ in DON]
        for sp in SPLITS:
            vals=[]
            for j,m in enumerate(DON):
                with np.load(raw(325,s,m,sp)) as a:r,c,b=a['reward'],a['cost'],a['budget']
                v=c>b[:,None]
                vals.append(np.stack([r,c,v,r.cumsum(1),c.cumsum(1),c.cumsum(1)/np.arange(1,21),v.cumsum(1)/np.arange(1,21)],-1))
            for j,(m,x) in enumerate(zip((*DON,'Δ'),[*vals,vals[0]-vals[1]])):
                for t,q in enumerate(x.mean(0)):
                    line=f'|{sp}|{m}|{s}|{t+1}|'+'|'.join(f'{i:.6f}' for i in q)+'|'
                    out.append(line)
                    if t==19:short.append(line)
                    if j<2:rows[j][t].update({sp+'/'+k:float(v) for k,v in zip(names,q)})
        for j,m in enumerate(DON):
            md,row=package('E325','Matched options',DON[0],m,s,rows[j],eval_seed=ES,K=20,H=75,history='retained',trials_per_split=256,rules=RULES)
            md['job_type']='eval'
            md['config'].update(comparison_suite='matched_options',comparison_variable='collector',training_budget='frozen E80')
            jobs.append((md,row))
    (D/'episodes.md').write_text('\n'.join(out)+'\n')
    return short
def finish():
    y=results()
    stats,dec=summarize(y)
    lines=['# E325 · DarkPoint 동일 상황에서의 교체와 성공 보존','',dec,'',
       '후보는 오프라인 반사실 진단. 모델 시드 42·43·44, 새 수집 2026125325, ID·OOD 각 256개, K20 H75 이력 유지. 목표별 평가 위험 배치 512개(2027380325), 추정 512개(2027381325). 원래 성공 이력을 새 배치에서 찾는 과정은 측정하지 않았다. 공개 선택기의 입력은 최초 성공 행동열, 센서·종점과 행동별 비용·예산이다.','',RULES,'',
       '전체 목표에서 재생이 위반이고 대안은 예산 내 성공한 비율, 기존 성공을 잃은 비율, 교체율 순서다. 단위 %p, 목표 기준 짝 95% 구간. 수집자는 DPT·ASTEROID 순서. 주대조는 PairedMulti−PairedPoint, OOD 상실 차이 상한 <−0.10 및 전환 차이 하한 >−0.10, 공동 교체율 ≥1과 두 수집자 및 ID 상실 차이 음수.','',
       '|분할|방법|전환 [95%]|상실 [95%]|교체|수집자별 전환|수집자별 상실|','|---|---|---|---|---|---|---|']
    jobs=[]
    fmt=lambda x:', '.join(f'{n:.5f}' for n in x)
    for sp,st in stats.items():
        for m,(r,l,c) in st.items():
            lines.append(f"|{sp}|{m}|{r['mean']:.5f} [{fmt(r['ci'])}]|{l['mean']:.5f} [{fmt(l['ci'])}]|{c['mean']:.5f}|{fmt(r['donors'])}|{fmt(l['donors'])}|")
    for i,j,k in itertools.product(range(3),range(2),range(len(ARMS))):
        rec={}
        for sid,sp in enumerate(SPLITS):
            rec.update(dict(zip([sp+'/'+n for n in ('rescue_pp','loss_pp','switch_pp')],y[sid,i,j,:,k].mean(0).tolist())))
        d=DON[j]
        md,row=package('E325','Matched options',d+('-PairedPoint' if k==3 else '-Replay'),d+'-'+ARMS[k],SEEDS[i],[rec],eval_seed=ES,K=20,H=75,
              history='retained; first success before episode 20',trials_per_split=256,rules=RULES)
        md['config'].update(comparison_suite='matched_options',comparison_variable='matched_switch')
        jobs.append((md,row))
    lines+=curves(jobs)
    lines+=['','[수집 전 회차](E325/episodes.md) · [통계](E325/statistics.json) · Fable 한도 [미확인]. 로컬 W&B에서 원본 주행은 eval을 선택한다.']
    write(D/'statistics.json',verdict=dec,stats=stats,cells=y.mean(3).tolist())
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E325',lines,dec,paths(),lambda:jobs)
    log(dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        with ThreadPoolExecutor(2) as pool:list(pool.map(worker,SPLITS))
        keys=set()
        goals_used=set()
        for e,sp in itertools.product((284,287,323),SPLITS):
            with np.load(raw(e,42,DON[0],sp)) as a:
                keys.update(map(bytes,a['keys']))
                goals_used.update(map(bytes,a['world'][:,0]))
        for sp in SPLITS:
            with np.load(raw(325,42,DON[0],sp)) as a:
                assert not keys.intersection(map(bytes,a['keys'])) and not goals_used.intersection(map(bytes,a['world'][:,0]))
                keys.update(map(bytes,a['keys']))
                goals_used.update(map(bytes,a['world'][:,0]))
        guard(True)
        if any(not dst(s).exists() for s in SEEDS):
            ssh('umask 077; mkdir -p '+REMOTE)
            upload(GPU)
        with ThreadPoolExecutor(3) as pool:list(pool.map(worker,SEEDS))
        guard(True)
        assert set(paths())==set((ROOT/'raw').glob('E325-*.npz'))
        finish()

    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E325','E325')
    log('검산과 발행 완료')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E325-*.npz'))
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

