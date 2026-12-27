"""Registered paired DarkRoom history intervention, no training."""
import json
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,SPEC,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
D=out(339)
PLAN=REPO/'research/protocols/20261222_room_restore.md'
GPU=P/'restore_gpu.py'
CODE=P/'prefix_model.py'
R='icrl_room_339'
ES=(2038460000,2038470000)
TASK=('HardA','HardB')
KINDS=('DPT','ASTEROID')
ARMS=['DPTFull','ASTEROIDFull','DPTRestore','ASTEROIDRestore']
keys=list(itertools.product((1,0),SEEDS))
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E339-{d}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def paths():return [dst(d,s,m) for d,s in keys for m in ARMS]
def model(s,m):return modeldir(83,s)/(m+'Full.msgpack')
def bank(d,s):
    g=np.indices((20,20)).reshape(2,-1).T
    np.random.RandomState(0).shuffle(g)
    g=g[-80:]
    with np.load(ROOT/'raw/E56-42-DPT-ID.npz') as prev:np.testing.assert_array_equal(g,prev['world'])
    starts=np.zeros((2,len(g),40,2),dtype='i')
    starts[1]=np.random.default_rng([ES[d],20]).integers(20,size=starts[1].shape)
    return dict(dim=20,seed=s,eval_seed=ES[d],world=g,starts=starts,modelcode=digest(CODE),protocol=digest(PLAN),
        **{m:np.frombuffer(model(s,m).read_bytes(),np.uint8) for m in KINDS})
def meta():
    fs=[Path(__file__),PLAN,SPEC,GPU,CODE,P/'prefix_world.py',P/'shape_publish.py',P/'public_options.py',ROOT/'raw/E56-42-DPT-ID.npz']
    for d,s in keys:
        fs.append(inp(d,s))
        with np.load(inp(d,s)) as a:
            for k,v in bank(d,s).items():np.testing.assert_array_equal(a[k],v)
        for m in KINDS:
            f=model(s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(SPEC)
            fs.extend((f,f.with_suffix('.json')))
    return dict(experiment_id='E339',baseline=ARMS[:2],comparison_suite='room_restore',comparison_variable='first_reward_episode_history',
        methods=ARMS,seeds=list(SEEDS),eval_seed=list(ES),attempts=1,tags=['E339','icrl-comparison','darkroom-restore'],
        training_budget='0 frozen E83',evaluation_protocol='ID/OOD K40 H200 Hard retained, 80 goals x 2 eval seeds',
        primary='Hard OOD ASTEROID Restore-Full cumulative reward with ID guard',template='curves, paired CIs and runs',trigger='24 verified raw files',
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
    if all(dst(d,s,m).exists() for m in ARMS):return
    src=inp(d,s)
    sig=digest(src)
    uploaded=False
    with (ROOT/'logs'/f'E339-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in ([True] if d==1 else [False,True]):
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu restore_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
                else:args=[sys.executable,'-Bu',str(GPU),str(src),str(dest(d,s)),sig,'v100']
                v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
                if v.returncode!=75:break
            if v.returncode!=75:break
            time.sleep(8)
        v.check_returncode()
    if rem:
        for m in ARMS:
            f=dst(d,s,m)
            if f.exists():continue
            sha=ssh('cd '+R+' && sha256sum '+f.name).split()[0]
            tmp=f.with_suffix('.incoming')
            sync(HOST+':'+R+'/'+f.name,str(tmp))
            assert digest(tmp)==sha and not f.exists()
            tmp.replace(f)
    log(f'E339 {TASK[d]} s{s} 4 arms complete')
RULES=PLAN.read_text().split('## 조건')[1].split('## 사전 기준')[0].strip()
eq=np.testing.assert_array_equal
def boundaries(first,restore):
    t=np.arange(8000)
    ep=(first-1)//200
    if not restore:return np.zeros((*first.shape,8000),'i2')
    return np.where((t>=first[...,None]) & (t//200==ep[...,None]),ep[...,None]*200,0)

def checked(d,s,m):
    with np.load(dst(d,s,m)) as a:
        assert a['signature']==digest(inp(d,s)) and a['seed']==s and a['dim']==20 and a['method']==m
        assert a['eval_seed']==ES[d] and a['device'] in ((3,1,2) if a['target']=='a6000' else (0,1,2,4,5,6,7))
        assert a['target'] in (('a6000',) if d else ('a6000','v100'))
        data=bank(d,s)
        for k in ('world','starts'):eq(a[k],data[k])
        x=a['actions']
        assert x.shape==(2,80,40,200) and x.max()<5 and x.min()>=0
        p=a['starts'].copy()
        hits=[]
        for u in np.moveaxis(x,-1,0):
            p=(p+np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])[u]).clip(0,19)
            hits.append((p==data['world'][None,:,None]).all(-1))
        t=np.stack(hits,-1)
        r=t.sum(-1)
        eq(r,a['reward'])
        v=t.reshape(2,80,8000)
        first=np.where(v.any(-1),v.argmax(-1)+1,8001)
        eq(a['right'].reshape(v.shape),np.broadcast_to(np.arange(8000),v.shape))
        eq(a['left'].reshape(v.shape),boundaries(first,m.endswith('Restore')))
        return r,first,x.reshape(v.shape)

def audit(actions,first):
    t=np.arange(8000)
    unchanged=(first<=200)|(first%200==0)|(first>8000)
    return int(np.sum((actions & ((t<first[...,None])|unchanged[...,None])).any(-1)))

def decompose(diff,first):
    ep=(first-1)//200
    k=np.arange(40)
    out={name:(diff*which).sum(-1) for name,which in [('discovery',k==ep[...,None]),('next',k==ep[...,None]+1),('later',k>ep[...,None])]}
    return out

def judge(stats,bad):
    a=stats['OOD']['ASTEROIDRestore']
    b=stats['ID']['ASTEROIDRestore']
    if bad:return '보류 · 첫 보상까지 행동 또는 무개입 경로 불일치'
    yes=a['mean']>=1 and a['ci'][0]>0 and min(a['models'])>0 and min(a['banks'])>0 and b['mean']>=0
    no=a['ci'][1]<1 or b['ci'][1]<0
    return ('지지' if yes else '기각' if no else '보류')+' · Hard OOD ASTEROID에서 첫 발견 회차의 이전 이력 가림으로 누적 Return 1%p 이상 개선 및 ID 평균 보존'

def estimate(delta,ix):
    # Evaluation seed x model seed x target, on common worlds.
    assert delta.shape==(2,3,80)
    targets=delta.mean((0,1))
    return dict(delta=float(targets.mean()),mean=float(targets.mean()/80),
        ci=np.percentile(targets[ix].mean(1)/80,[2.5,97.5]).tolist(),
        models=(delta.mean((0,2))/80).tolist(),banks=(delta.mean((1,2))/80).tolist(),
        per_cell=delta.mean(-1).tolist())

def label(m):
    return m+(' [혼합 · 휴리스틱 포함]' if m.endswith('Restore') else '')

def signed(arr):
    return ' / '.join(f'{v:+.3f}' for v in arr)

def finish():
    jobs=[];stats={};audits={};totals={}
    pre=[RULES,'','정규화 차이는 8000 행동 대비 %p다. 최초 보상 미발견은 8001 행동으로 센다. 두 평가 시드와 세 모델 시드를 목표별로 평균해 동일 목표 단위로 95% 구간을 구했다.','']
    curves=['# E339 · Hard 전 회차와 동일 목표 대응 차이','',*pre,
        '|평가 시드|모델 시드|분할|방법|대조|회차|Return|누적 Return|평균 Cost|누적 Cost|회차 위반율|누적 회차 위반율|',
        '|---|---|---|---|---|---:|---:|---:|---|---|---|---|']
    table=['|분할|방법|누적 Return|DPTFull 대비|ASTEROIDFull 대비|최초 보상까지 행동 수|평균 Cost|회차 위반율|','|---|---|---:|---:|---:|---:|---|---|']
    paired=['|분할|같은 모델 Full 대비|누적 Return 차이|정규화 차이 %p [95%]|모델 42·43·44 %p|평가 시드별 %p|평균 Cost|회차 위반율|','|---|---|---:|---:|---|---|---|---|']
    phase=['|분할|Full 대비|발견 회차 ΔReturn|다음 회차 ΔReturn|발견 이후 모든 회차 ΔReturn|가림 가능 경로|전체|평균 Cost|회차 위반율|','|---|---|---:|---:|---:|---:|---:|---|---|']
    reward=np.zeros((4,2,3,2,80,40),dtype=int)
    first=np.zeros(reward.shape[:-1],dtype=int)
    for d,s in keys:
        i=SEEDS.index(s)
        actions=[]
        for j,m in enumerate(ARMS):
            r,f,x=checked(d,s,m)
            reward[j,d,i]=r
            first[j,d,i]=f
            actions.append(x)
            rows=[dict(episode=t+1) for t in range(40)]
            if j>=2:
                audits[f'{ES[d]}-{s}-{m}']=audit(x!=actions[j-2],first[j-2,d,i])
            for h,sp in enumerate(SPLITS):
                for ref in (None,0,1):
                    v=r[h] if ref is None else r[h]-reward[ref,d,i,h]
                    for t,(a,c) in enumerate(zip(v.mean(0),v.cumsum(1).mean(0))):
                        baseline='원값' if ref is None else ARMS[ref]+' 대비'
                        curves.append(f'|{ES[d]}|{s}|{sp}|{label(m)}|{baseline}|{t+1}|{a:.5f}|{c:.5f}|해당 없음|해당 없음|해당 없음|해당 없음|')
                        if ref is None:
                            rows[t].update({sp+'/reward':float(a),sp+'/cumulative_return':float(c)})
                        else:rows[t][sp+'/delta_vs_'+ARMS[ref]]=float(c)
            base=ARMS[j-2] if j>=2 else ARMS[1-j]
            md,row=package('E339','DarkRoom Restore',TASK[d]+'-'+base,TASK[d]+'-'+m,s,rows,eval_seed=ES[d],
                K=40,H=200,history='retained',trials_per_split=80,rules=RULES)
            md['job_type']='eval'
            md['config'].update(comparison_suite='room_restore',comparison_variable='first_reward_episode_history',training_budget='0 frozen E83')
            jobs.append((md,row))
    bad=sum(audits.values())
    ix=np.random.default_rng(2038480000).integers(80,size=(10000,80))
    for h,sp in enumerate(SPLITS):
        st=stats[sp]={};totals[sp]={}
        v=reward[:,:,:,h].sum(-1)
        for j,m in enumerate(ARMS):
            totals[sp][m]=dict(ret=float(v[j].mean()),dpt=estimate(v[j]-v[0],ix),asteroid=estimate(v[j]-v[1],ix),first=float(first[j,:,:,h].mean()))
            table.append(f'|{sp}|{label(m)}|{v[j].mean():.5f}|{(v[j]-v[0]).mean():+.5f}|{(v[j]-v[1]).mean():+.5f}|{first[j,:,:,h].mean():.3f}|해당 없음|해당 없음|')
            if j<2:continue
            f=first[j-2,:,:,h]
            diff=reward[j,:,:,h]-reward[j-2,:,:,h]
            gains=decompose(diff,f)
            if not bad:
                eq(first[j,:,:,h],f)
                eq(gains['discovery']+gains['later'],diff.sum(-1))
            obs=st[m]=estimate(diff.sum(-1),ix)
            obs['phase']={k:estimate(vv,ix) for k,vv in gains.items()}
            obs['active']=int(((f>200)&(f<8000)&(f%200!=0)).sum())
            lo,hi=obs['ci']
            paired.append(f"|{sp}|{label(m)}|{obs['delta']:+.4f}|{obs['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}]|{signed(obs['models'])}|{signed(obs['banks'])}|해당 없음|해당 없음|")
            phase.append(f"|{sp}|{label(m)}|{gains['discovery'].mean():+.4f}|{gains['next'].mean():+.4f}|{gains['later'].mean():+.4f}|{obs['active']}|480|해당 없음|해당 없음|")
    dec=judge(stats,bad)
    lines=['# E339 · DarkRoom Hard 발견 회차 이력 가림과 복원','',dec,'',*pre,
        f'첫 보상 이전 또는 무개입 경로의 행동 불일치 {bad}건. 발견 이후 모든 회차에는 바로 다음 회차도 포함한다. 미발견은 각 기여를 0으로 센다.',
        '',*paired,'',*table,'',*phase,'','[전 회차 및 대응 차이](E339/episodes.md) · [통계](E339/statistics.json) · Fable 한도 [미확인]']
    assert len(jobs)==len(paths())==24
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    write(D/'statistics.json',verdict=dec,stats=stats,totals=totals,audit=audits)
    report('E339',lines,dec,paths(),lambda:jobs)
    log('E339 '+dec)

def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not f.exists() for f in paths()):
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
    finalize('E339','E339')
    log('E339 검산과 발행 완료')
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

