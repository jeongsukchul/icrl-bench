"""Registered paired DarkRoom sample intervention, no training."""
import json
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,SPEC,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
D=out(329)
PLAN=REPO/'research/protocols/20261222_room_phase.md'
GPU=P/'phase_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_room_329'
ES=2026125324
TASK={10:'Easy',20:'Hard'}
KINDS=['DPT','ASTEROID','Point','Gaussian8','FM8']
FILES=KINDS+['FitPoint','FitGaussian','FitFM']
import room_spread as old
import shutil
BASE=[k+'Full' for k in KINDS]
NEW=[k+q for k in ('Gaussian8','FM8') for q in ('Before','After')]
ARMS=BASE+NEW
keys=list(itertools.product((20,10),SEEDS))
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E329-{d}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def paths():return [dst(d,s,m) for d,s in keys for m in ARMS]
def model(d,s,m):return modeldir(83 if d==20 else 84,s)/(m+'Full.msgpack')
def bank(d,s):
    g=np.indices((d,d)).reshape(2,-1).T
    np.random.RandomState(0).shuffle(g)
    g=g[4*len(g)//5:]
    with np.load(ROOT/f'raw/E{56 if d==20 else 55}-42-DPT-ID.npz') as prev:np.testing.assert_array_equal(g,prev['world'])
    starts=np.zeros((2,len(g),40,2),dtype='i')
    starts[1]=np.random.default_rng([ES,d]).integers(d,size=starts[1].shape)
    return dict(dim=d,seed=s,eval_seed=ES,world=g,starts=starts,modelcode=digest(CODE),protocol=digest(PLAN),
        **{m:np.frombuffer(model(d,s,m).read_bytes(),np.uint8) for m in FILES})
def meta():
    old.guard(True)
    checks=read(old.D/'check.json')['sha256']
    fs=[Path(old.__file__),old.D/'check.json',old.D/'manifest.json',Path(__file__),PLAN,SPEC,GPU,CODE,P/'prefix_world.py',P/'shape_publish.py',P/'public_options.py']
    for d,s in keys:
        fs.append(inp(d,s))
        for m in BASE:
            f=old.dst(d,s,m)
            assert digest(f)==checks[f.name]
            fs.append(f)
        for m in FILES:
            f=model(d,s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(SPEC)
            fs.extend((f,f.with_suffix('.json')))
    return dict(experiment_id='E329',baseline=['DPTFull','ASTEROIDFull','FM8Full','Gaussian8Full'],comparison_suite='room_phase',comparison_variable='diversity_by_first_reward',
        methods=ARMS,seeds=list(SEEDS),eval_seed=ES,attempts=1,tags=['E329','icrl-comparison','darkroom-phase'],
        training_budget='0 frozen E83 E84',evaluation_protocol='ID/OOD K40 Easy H100 Hard H200 public full',
        primary='Hard OOD FM8Full-FM8Before return and time to first reward, Hard ID guard',template='curves, paired CIs and runs',trigger='24 new and 30 verified controls',
        files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')
def upload(f):
    sync(str(f),HOST+':'+R+'/'+f.name)
    assert ssh('cd '+R+' && sha256sum '+f.name).split()[0]==digest(f)
def worker(k):
    d,s=k
    guard()
    if all(dst(d,s,m).exists() for m in NEW):return
    src=inp(d,s)
    sig=digest(src)
    rem=d==20
    if rem:
        upload(src)
        args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu phase_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
    else:args=[sys.executable,'-Bu',str(GPU),str(src),str(dest(d,s)),sig,'v100']
    with (ROOT/'logs'/f'E329-{d}-{s}.log').open('a') as fh:
        while True:
            guard()
            v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
            if v.returncode!=75:break
            time.sleep(20)
        v.check_returncode()
    if rem:
        for m in NEW:
            f=dst(d,s,m)
            if f.exists():continue
            sha=ssh('cd '+R+' && sha256sum '+f.name).split()[0]
            tmp=f.with_suffix('.incoming')
            sync(HOST+':'+R+'/'+f.name,str(tmp))
            assert digest(tmp)==sha and not f.exists()
            tmp.replace(f)
    log(f'E329 {TASK[d]} s{s} 4 interventions complete')
def checked(d,s,m):
    with np.load(dst(d,s,m)) as a:
        if m in BASE:assert digest(dst(d,s,m))==digest(old.dst(d,s,m))
        src=old.inp(d,s) if m in BASE else inp(d,s)
        assert a['signature']==digest(src) and a['seed']==s and a['dim']==d and a['method']==m
        data=bank(d,s)
        for k in ('world','starts'):np.testing.assert_array_equal(a[k],data[k])
        x=a['actions']
        assert x.shape==(2,d*d//5,40,d*10) and x.max()<5
        p=a['starts'].copy()
        hits=[]
        for u in np.moveaxis(x,-1,0):
            p=(p+np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])[u]).clip(0,d-1)
            hits.append((p==data['world'][None,:,None]).all(-1))
        t=np.stack(hits,-1)
        r=t.sum(-1)
        np.testing.assert_array_equal(r,a['reward'])
        v=t.reshape(2,d*d//5,-1)
        return r,np.where(v.any(-1),v.argmax(-1)+1,400*d+1)
RULES=PLAN.read_text().split('## 조건')[1].split('## 사전 기준')[0].strip()
def judge(stats,bad):
    a=stats['Hard']['OOD']['FM8Before']
    b=stats['Hard']['ID']['FM8Before']
    if bad:return '보류 · 최초 보상까지 행동 일치 조건 미충족'
    yes=a['mean']>=1 and a['ci'][0]>0 and a['time_ci'][0]>0 and b['mean']>=0
    no=a['ci'][1]<1 or a['time_ci'][1]<=0
    return ('지지' if yes else '기각' if no else '보류')+' · Hard OOD에서 발견 전 FM8 표본 다양성의 실용적 보상 증가와 발견 단축'

def finish():
    stats={}
    jobs=[]
    pre=[RULES,'','모델과 평가 시드는 원본과 같다. 기존 목표 재사용 탐색 분석이다. 미발견 시 첫 보상까지 행동 수는 40H+1이다. Before·After는 모두 [혼합 · 휴리스틱 포함]이다.','']
    table=['|난이도|분할|방법|누적 Return|DPT 대비|ASTEROID 대비|최초 보상까지 행동 수|평균 Cost|회차 위반율|','|---|---|---|---:|---:|---:|---:|---|---|']
    curves=['# E329 · 회차별 평균과 동일 과제 대응 차이','',*pre,'|난이도|분할|방법|시드|회차|Return|누적 Return|Cost|위반율|','|---|---|---|---|---|---|---|---|---|']
    paired=['|난이도|분할|Full에서 뺀 조건|누적 Return 차이|정규화 %p [95%]|시드별 %p|발견 단축 행동 수 [95%]|평균 Cost|회차 위반율|','|---|---|---|---:|---:|---|---:|---|---|']
    audit={}
    for d,case in TASK.items():
        st=stats[case]={}
        a=[[checked(d,s,m) for s in SEEDS] for m in ARMS]
        reward=np.array([[t[0] for t in row] for row in a])
        first=np.array([[t[1] for t in row] for row in a])
        for j,m in enumerate(ARMS):
            refindex=ARMS.index(m.split('8')[0]+'8Full') if m in NEW else None
            for i,s in enumerate(SEEDS):
                if m.endswith('After'):
                    with np.load(dst(d,s,m)) as x,np.load(dst(d,s,ARMS[refindex])) as y:
                        diff=(x['actions']!=y['actions']).reshape(2,d*d//5,-1)
                    early=diff&(np.arange(400*d)<first[refindex,i,:,:,None])
                    audit[f'{case}-{s}-{m}']=early.any(-1).sum(-1).tolist()
                rows=[dict(episode=t+1) for t in range(40)]
                for sid,sp in enumerate(SPLITS):
                    for label,ref in [('',None),('-DPT',0),('-ASTEROID',1)]+([('-Full',refindex)] if m in NEW else []):
                        v=reward[j,i,sid]
                        if ref is not None:v=v-reward[ref,i,sid]
                        for t,(r,c) in enumerate(zip(v.mean(0),v.cumsum(1).mean(0))):
                            curves.append(f'|{case}|{sp}|{m}{label}|{s}|{t+1}|{r:.6f}|{c:.6f}|해당 없음|해당 없음|')
                            if ref is None:rows[t].update({sp+'/reward':float(r),sp+'/cumulative_return':float(c)})
                base=ARMS[refindex] if m in NEW else 'ASTEROIDFull' if m=='DPTFull' else 'DPTFull'
                md,row=package('E329','DarkRoom phase',case+'-'+base,case+'-'+m,s,rows,
                   eval_seed=ES,K=40,H=10*d,history='retained',trials_per_split=d*d//5,rules=RULES)
                md['job_type']='eval'
                md['config'].update(comparison_suite='room_phase',comparison_variable='diversity_by_first_reward',
                    training_budget='0 frozen',source='E324' if m in BASE else 'E329')
                jobs.append((md,row))
        for sid,sp in enumerate(SPLITS):
            st[sp]={}
            v=reward[:,:,sid].sum(-1)
            for j,m in enumerate(ARMS):
                table.append(f'|{case}|{sp}|{m}|{v[j].mean():.5f}|{(v[j]-v[0]).mean():+.5f}|{(v[j]-v[1]).mean():+.5f}|{first[j,:,sid].mean():.3f}|해당 없음|해당 없음|')
            ix=np.random.default_rng(2027390329+d).integers(v.shape[-1],size=(10000,v.shape[-1]))
            for m in NEW:
                j=ARMS.index(m)
                k=ARMS.index(m.split('8')[0]+'8Full')
                diff=v[k]-v[j]
                norm=diff/(4*d)
                dt=first[j,:,sid]-first[k,:,sid]
                def ci(z):return np.quantile(z.mean(0)[ix].mean(1),[.025,.975]).tolist()
                lo,hi=ci(norm)
                l,h=ci(dt)
                st[sp][m]=dict(mean=norm.mean(),ci=[lo,hi],seeds=norm.mean(1).tolist(),delta=diff.mean(),
                    time=dt.mean(),time_ci=[l,h],time_seeds=dt.mean(1).tolist())
                seeds=', '.join(f'{a:+.4f}' for a in norm.mean(1))
                paired.append(f'|{case}|{sp}|{m}|{diff.mean():+.5f}|{norm.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]|{seeds}|{dt.mean():+.3f} [{l:+.3f}, {h:+.3f}]|해당 없음|해당 없음|')
    bad=sum(map(sum,audit.values()))
    dec=judge(stats,bad)
    lines=['# E329 · DarkRoom 최초 보상 전후 표본 다양성','',dec,'',*pre,f'After 최초 보상까지 행동 불일치 {bad}건. 발견 단축은 개입−Full, 보상은 Full−개입이다.','',*paired,'',*table,'','[전 회차 및 대응 차이](E329/episodes.md) · [통계](E329/statistics.json) · Fable 한도 [미확인]']
    assert len(jobs)==len(paths())==54
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    write(D/'statistics.json',verdict=dec,stats=stats,audit=audit)
    report('E329',lines,dec,paths(),lambda:jobs)
    log('E329 '+dec)

def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not dst(20,s,m).exists() for m in NEW for s in SEEDS):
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
    finalize('E329','E329')
    log('E329 검산과 발행 완료')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not any(f.exists() for f in paths())
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        for k in keys:write(inp(*k),**bank(*k))
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError

