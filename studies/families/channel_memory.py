"""E287: signed channel moments, sparse readout at inference, conditional fresh evaluation."""
import fcntl,itertools,json,os,sys,subprocess,time,traceback
from pathlib import Path
import numpy as np
import delayed_reward as old
import collector_training as coll
from prefix_spec import REPO,ROOT,SPLITS,SEEDS,modeldir,out,raw,digest,write
from main_review_watch import paused
from shape_publish import package,report

D=out(287)
P=Path(__file__).parent
PLAN=REPO/'research/protocols/20261222_channel_memory.md'
ES,BS=2026125287,2026151287
DON=old.DON
FIT=('Zero','Mask','Mean')
NAMES=('Zero','Mask','Joint','Shift','Origin','Mean','First')
JOBS=list(itertools.product(SPLITS,DON,SEEDS))
read=old.read
fitfile=lambda m:raw(287,0,m,'fit')
probe=lambda sp,d,s:raw(287,s,d+'Read',sp)
roll=lambda sp,d,s:raw(287,s,d,sp)
basepaths=[fitfile(m) for m in FIT]+[probe('Dev',DON[0],s) for s in SEEDS]
allpaths=basepaths+[f(*j) for j in JOBS for f in (roll,probe)]
rules=('Zero·Mean·Mask·Shift [혼합 · 휴리스틱 포함]. [휴리스틱] 학습·추론에서 34개 필드 각각으로 모든 전이를 가중해 열의 절댓값 합으로 나누고 전체 평균도 준다. '
       '[휴리스틱] 빈 행은 Zero에서 0, Mean에서 전체 평균으로 채운다. '
       '[휴리스틱] Mask는 학습과 진단에서 보상을 0으로 한 Zero다. [휴리스틱] Shift는 평가에서만 Zero의 종료 보상 19개를 한 회차 뒤로 순환한다. '
       '[휴리스틱] Origin은 채점 때 원점, [휴리스틱] First는 채점 때 첫 성공의 공개 결과 위치다. '
       '[휴리스틱] delayed는 18회까지 성공 후 19회 실패, miss는 19회까지 미발견, all은 전체다. '
       '[정답 참조] 목표 xy/1.5는 감독과 채점에만 사용한다.')

def log(msg):
    line=time.strftime('%F %T KST | E287 ')+msg
    print(line,flush=True)
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)

def meta():
    sources=[Path(__file__),PLAN,P/'delayed_reward.py',P/'collector_training.py',P/'collector_pair.py',
             P/'shape_publish.py',P/'context_probe.py',P/'prefix_run.py',P/'prefix_model.py',P/'commit_gpu.sh',P/'device.sh']
    for e in (282,284,285):
        check=out(e)/'check.json'
        sources.append(check)
        files=([old.fitfile(t,'Full') for t in old.TS] if e==285 else
               [raw(e,s,DON[0],sp) for s in SEEDS for sp in SPLITS])
        for f in files:
            assert read(check)['sha256'][f.name]==digest(f)
            sources.append(f)
    for s,d in itertools.product(SEEDS,DON):
        f=modeldir(80,s)/(d+'.msgpack')
        assert read(f.with_suffix('.json'))['sha']==digest(f)
        sources.append(f)
    return dict(experiment_id='E287',attempt=1,comparison_suite='channel_memory',comparison_variable='empty_channel',
        methods=[*NAMES,*DON],baseline='Joint',seeds=list(SEEDS),joint_seeds=list(old.TS),eval_seed=ES,dev_seed=coll.ES,
        training_budget='768 histories, 3 deterministic multitask Lasso fits',bootstrap=BS,K=20,H=75,retained_history=True,
        evaluation_protocol='dev gate E284 ID ASTEROIDFull then fresh worlds 256/split, episode 19',
        expected=[6,30],trigger='6 gate stop or 30 verified arrays',template='goal MSE, missing evidence and paired collector curves',
        tags=['icrl-comparison','E287','channel_memory'],sha256={str(f.relative_to(REPO)):digest(f) for f in sources})

def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert read(D/'manifest.json')==meta() and digest(PLAN)==digest(D/'registered.md')


def features(x,mode):
    if mode=='Mask':
        x=x.copy()
        x[:,-1]=0
    mass=np.abs(x).sum(0)
    mean=x.mean(0)
    z=x.T@x
    z/=np.where(mass>0,mass,1.)[:,None]
    if mode=='Mean':z[mass==0]=mean
    return np.r_[mean,z.ravel()]

def kkt(x,y,b):
    g=x.T@(y-x@b)/len(y)
    size=np.linalg.norm(b,axis=1)
    use=size>0
    residual=np.maximum(np.linalg.norm(g,axis=1)-.03,0)
    residual[use]=np.linalg.norm(g[use]-.03*b[use]/size[use,None],axis=1)
    return residual

def solve(x,y):
    b=np.zeros((x.shape[1],2))
    # Gram form. Skip zero rows only when their conditional optimum is zero.
    gram=np.asfortranarray(x.T@x/len(y))
    r=x.T@y/len(y)
    trace=[]
    for epoch in range(5000):
        if not epoch%25:guard()
        for j in range(len(b)):
            if gram[j,j]==0:continue
            a=r[j]+gram[j,j]*b[j]
            norm=np.hypot(*a)
            if norm<=.03 and not b[j].any():continue
            v=a*((1-.03/norm)/gram[j,j]) if norm>.03 else np.zeros(2)
            r-=gram[:,j,None]*(v-b[j])
            b[j]=v
        error=kkt(x,y,b).max()
        trace.append(error)
        if error<=1e-6:return b,trace
    raise RuntimeError(f'KKT residual {trace[-1]} after 5000 sweeps')

def fit(m):
    path=fitfile(m)
    a=[];y=[]
    for s in SEEDS:
        x,n,w,*_=old.data(282,'ID',DON[0],s)
        if s==42:ref=w
        np.testing.assert_array_equal(ref,w)
        a.extend([features(v[:l].astype(float),m) for v,l in zip(x,n)])
        y.extend(w[:,0].astype(float)/1.5)
    x=np.stack(a)
    y=np.stack(y)
    xm=x.mean(0);ym=y.mean(0);scale=np.maximum(x.std(0),.05)
    z=(x-xm)/scale
    if not path.exists():
        b,trace=solve(z,y-ym)
        write(path,protocol=digest(PLAN),method=m,b=b,kkt=trace,xm=xm,scale=scale,ym=ym)
        log(f'{m} {len(trace)}회 순회, 최적성 잔차 {trace[-1]:.3g}')
    with np.load(path) as f:
        assert f['method']==m and f['protocol']==digest(PLAN)
        for k,v in [('xm',xm),('scale',scale),('ym',ym)]:np.testing.assert_array_equal(f[k],v)
        assert kkt(z,y-ym,f['b']).max()<=1e-6 and len(f['kkt'])<=5000
        coef=f['b']/scale[:,None]
        return np.vstack([coef,ym-xm@coef])

def predict(x,n,m,w):
    def one(h):
        obs=features(h,m)
        y=obs@w[:-1]+w[-1]
        # Rebuild active coordinates without forming the moment matrix.
        check=w[-1].copy()
        for j in np.flatnonzero(w[:-1].any(1)):
            row,col=divmod(j,34)
            coldata=h[:,col] if m!='Mask' or col!=33 else np.zeros(len(h))
            value=coldata.mean()
            if row:
                key=h[:,row-1] if m!='Mask' or row!=34 else np.zeros(len(h))
                den=np.abs(key).sum()
                if den:value=coldata@key/den
                elif m!='Mean':value=0.
            check+=value*w[j]
        np.testing.assert_allclose(y,check,rtol=0,atol=1e-9)
        return y
    return np.stack([one(a[:l]) for a,l in zip(x,n)])

def diagnostic(sp,d,s,weights):
    guard()
    dest=probe(sp,d,s)
    src=raw(284,s,d,'ID') if sp=='Dev' else roll(sp,d,s)
    with np.load(src) as a:
        n=a['length'][:,:19].sum(1).astype(int)
        x=a['seq'][:,:1425].astype(float)
        x[np.arange(1425)>=n[:,None]]=0
        ends=np.nonzero(x[:,:,-2])[1].reshape(256,19)
        idx=np.arange(256)
        r=a['reward'][:,:19]
        np.testing.assert_array_equal(r,x[idx[:,None],ends,-1])
        y=a['world'][:,0].astype(float)/1.5
    meta=dict(source=digest(src),protocol=digest(PLAN),truth=y,weights=[digest(fitfile(m)) for m in FIT],
              delayed=(r[:,:18].sum(1)>0)&(r[:,18]==0),miss=r.sum(1)==0)
    first=x[idx,ends[idx,r.argmax(1)],29:31]
    first[meta['miss']]=np.nan
    assert np.nanmax(np.linalg.norm(first-y,axis=1))<=.20001
    if not dest.exists():
        full,mask,mean=[predict(x,n,m,w) for m,w in zip(FIT,weights[:3])]
        joint=np.stack([old.numpy_read(w,x,n) for w in weights[3:]])
        x[idx[:,None],ends,-1]=np.roll(r,1,axis=1)
        shift=predict(x,n,'Zero',weights[0])
        write(dest,**meta,pred=np.stack([full,mask,*joint,shift,np.zeros_like(y),mean,first]))
    with np.load(dest) as z:
        for k,v in meta.items():np.testing.assert_array_equal(z[k],v)
        p=z['pred']
        assert p.shape==(9,256,2) and np.isfinite(p[:-1]).all()
        np.testing.assert_array_equal(first,p[-1])
        loss=np.square(p-y).mean(-1)
        return np.stack([loss[0],loss[1],loss[2:5].mean(0),*loss[5:]]),meta['delayed'],meta['miss']

def analyze(rows):
    res={}
    for label,sel in [('delayed',1),('miss',2),('all',0)]:
        masks=np.stack([r[sel] if sel else np.ones(256,bool) for r in rows])
        n=masks.sum(1)
        stat=res[label]=dict(n=n.tolist())
        if not n.min():continue
        e=np.stack([v[0][:7 if sel==1 else 6] for v in rows])
        cells=np.stack([v[:,k].mean(1) for v,k in zip(e,masks)])
        assert np.isfinite(cells).all()
        g=np.stack([e[:,1]-e[:,0],.5*e[:,4]-e[:,0],e[:,2]-e[:,0],e[:,3]-e[:,0],e[:,0]-e[:,2],e[:,5]-e[:,0]],1)
        diff=np.stack([v[:,k].mean(1) for v,k in zip(g,masks)])
        ci=None
        if n.min()>=30:
            ix=np.random.default_rng(BS).integers(0,256,size=(10000,256))
            boot=sum((v*k)[:,ix].sum(2)/k[ix].sum(1) for v,k in zip(g,masks))/3
            ci=np.quantile(boot,[.025,.975],axis=1).T.tolist()
        stat.update(cells=cells.tolist(),mse=cells.mean(0).tolist(),diff=diff.mean(0).tolist(),G=diff[:,0].tolist(),ci=ci)
    return res

def eligible(a):
    if any('diff' not in v for v in a.values()):return False
    g,b,j,t=a['delayed']['diff'][:4]
    return g>=.01 and min(b,j,t,a['all']['diff'][0],a['all']['diff'][2])>0 and a['miss']['diff'][4]<.01

def classify(a):
    if any(not v.get('ci') for v in a.values()):return '채널별 기억 보류'
    hit=a['delayed']
    lo,hi=np.array(hit['ci'][:4]+[a['all']['ci'][0],a['all']['ci'][2]]).T
    mlo,mhi=a['miss']['ci'][4]
    if hit['diff'][0]>=.01 and min(*lo,*hit['G'])>0 and mhi<.01:return '채널별 기억 회복 후보'
    if mlo>=.01:return '미발견 손해로 확대 중단'
    if hi[0]<.01 or min(hi[1:])<=0:return '채널별 기억 확대 중단'
    return '채널별 기억 보류'

def mechanism(a):
    v=a['miss']
    if not v.get('ci'):return '평균 채움 영향 보류'
    l,u=v['ci'][5]
    if l>0 and v['diff'][5]>=.01:return '평균 채움의 실용 손해 후보'
    if u<.01:return '실용 손해 주장 중단'
    return '평균 채움 영향 보류'

def verify(path,sp,d,s):
    with np.load(path) as z:
        assert z['seed']==s and z['method']==d and z['split']==sp and z['eval_seed']==ES
        assert z['protocol']==digest(PLAN)
        x=z['seq']
        for k,v in coll.c.stats(x).items():np.testing.assert_array_equal(z[k],v)
        assert np.all(z['length'][z['reward']==0]==75) and np.all(z['budget']>0)
        return {k:z[k] for k in ('world','keys','budget','reward','cost')}|dict(start=x[:,0,:27])

def worker(s):
    import jax
    guard(True)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'V100' in jax.devices()[0].device_kind
    assert s in SEEDS and eligible(read(D/'screen.json'))
    coll.ES=ES
    fn=None
    for sp,d in itertools.product(SPLITS,DON):
        guard()
        path=roll(sp,d,s)
        if not path.exists():
            if fn is None:fn=coll.collect_direct(s)
            a=fn(s,d,sp)
            tmp=D/(path.name+'.part.npz')
            write(tmp,**a,**coll.c.stats(a['seq']),seed=s,method=d,split=sp,eval_seed=ES,protocol=digest(PLAN))
            verify(tmp,sp,d,s)
            tmp.replace(path)
            log(f's{s} {sp} {d} 수집 검산')
        verify(path,sp,d,s)

def collect():
    todo=[s for s in SEEDS if any(not roll(sp,d,s).exists() for sp,d in itertools.product(SPLITS,DON))]
    running={}
    failed=[]
    while running or todo:
        guard()
        for gpu,(s,proc) in list(running.items()):
            if proc.poll() is None:continue
            del running[gpu]
            if proc.returncode==8:todo.append(s)
            elif proc.returncode:failed.append((s,proc.returncode))
        if failed:
            if not running:raise RuntimeError(failed)
        else:
            for gpu in (2,4,7,0):
                if not todo:break
                if gpu in running:continue
                s=todo.pop(0)
                with (ROOT/f'logs/E287-{s}.log').open('a') as f:
                    cmd=['bash',str(P/'commit_gpu.sh'),str(gpu),f'E287-{s}',Path(__file__).name]
                    running[gpu]=(s,subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT))
        if todo or running:time.sleep(5)
    with np.load(coll.c.prev.h.DATA) as z:seen=set(map(bytes,z['layout']))
    for e,sp in itertools.product((282,284),SPLITS):
        with np.load(raw(e,42,DON[0],sp)) as z:seen.update(map(bytes,z['world']))
    scenes={}
    curves={}
    for j in JOBS:
        sp,d,s=j
        a=verify(roll(*j),*j)
        for name in ('world','keys','budget','start'):
            np.testing.assert_array_equal(scenes.setdefault((sp,name),a[name]),a[name])
        curves[j]=coll.c.curve(a)
    for sp in SPLITS:
        maps=set(map(bytes,scenes[sp,'world']))
        assert len(maps)==256 and not seen&maps
        seen.update(maps)
    return curves

def publish_result(stats,curves,paths):
    passed=eligible(stats['Dev'])
    dec=classify(stats['ID_ASTEROIDFull']) if passed else '개발 자료에서 채널별 기억 확대 중단'
    setting=('E282 ID ASTEROIDFull 42·43·44의 256지도에서 768개 이력. K20 H75, 회차 간 공개 이력 유지, 물리와 예산 복원, 진단 입력 1–19회. '
             'Joint는 E285 동시 학습 61·62·63의 MSE 평균이다. Zero·Mean·Mask는 결정론 희소 회귀이며 s00은 식별자다. '
             '개발용 E284 ID ASTEROIDFull 평가 2026125284, 256개 지도다. ')
    if passed:setting+='새 평가 2026125287, ID·OOD 각 256지도, 동결 ASTEROIDFull·DPTFull 각 42·43·44.'
    else:setting+='개발 조건 미달로 신규 지도 수집과 주행 평가를 시작하지 않았다.'
    lines=['# E287 · DarkPoint 채널별 목표 기억','',f'**{dec}**','',setting,'',rules,'',
           '주지표는 목표 좌표 MSE다. G=Mask−Zero, B=Origin/2−Zero, J=Joint−Zero, T=Shift−Zero, M=Zero−Joint, A=Mean−Zero다. '
           'G·B·J·T는 클수록, 미발견 손해 M은 작을수록 유리하다. 구간은 고정 모델에서 지도 재표집 95%다. '
           '공개 필드별 고정 변환과 희소 회귀의 결합 결과다. 직접 정책은 이력 수집자다.']
    entries=[]
    def add(kind,m,t,rows):
        cfg,_=package('E287','Channel memory','Joint',m,t,rows,K=20,H=75,retained_history=True,eval_seed=ES if passed else coll.ES)
        cfg['job_type']=kind
        cfg['config'].update(comparison_suite='channel_memory',comparison_variable='empty_channel',rules=rules,
            training_budget='multitask Lasso' if kind=='train' else 'frozen',updates=len(rows) if kind=='train' else 0)
        entries.append((cfg,rows))
    for m in FIT:
        with np.load(fitfile(m)) as z:
            trace=z['kkt']
            lines+=['',f"{m} [혼합 · 휴리스틱 포함] 순회 {len(trace)}회, 최적성 잔차 {trace[-1]:.3g}."]
            add('train',m+'Fit',0,[{'train/sweep':k+1,'train/kkt':float(v)} for k,v in enumerate(trace)])
    header=['','|이력·조건|지도 수 42·43·44|Zero|Mask|Joint|Shift|Origin [휴리스틱]|Mean|First [휴리스틱]|',
            '|---|---|---|---|---|---|---|---|---|']
    lines+=header
    cells=['# E287 · 시드별 좌표 오차','',setting,'',rules]+header
    contrasts=['','|이력·조건|G|B|J|T|M|A|','|---|---|---|---|---|---|---|']
    fmt=lambda v:'|'.join(f'{x:.6f}' for x in v)+('|—' if len(v)==6 else '')
    for key,block in stats.items():
        for label,a in block.items():
            if 'mse' not in a:
                lines.append(f"|{key} {label}|{a['n']}|[미확인]|—|—|—|—|—|—|")
                continue
            lines.append(f"|{key} {label}|{a['n']}|{fmt(a['mse'])}|")
            for s,v,n in zip(SEEDS,a['cells'],a['n']):cells.append(f'|{key} {label} s{s}|{n}|{fmt(v)}|')
            items=[]
            for j,v in enumerate(a['diff']):
                ci='[%.6f, %.6f]'%tuple(a['ci'][j]) if a['ci'] else '[미확인]'
                items.append(f'{v:+.6f} {ci}')
            contrasts.append('|'+key+' '+label+'|'+'|'.join(items)+'|')
    for sidx,s in enumerate(SEEDS):
        for j,name in enumerate(NAMES):
            row={}
            for key,block in stats.items():
                for label,a in block.items():
                    if 'mse' in a and j<len(a['mse']):
                        row[key.replace('_','/')+'/'+label+'/goal_mse']=a['cells'][sidx][j]
            add('diagnostic',name,s,[row])
    lines+=contrasts+['','[시드별 진단](E287/cells.md) · train/kkt, diagnostic goal_mse. Fable 독립 검토 [미확인].']
    (D/'cells.md').write_text('\n'.join(cells+contrasts)+'\n')
    if passed:
        lines+=['','ID ASTEROIDFull 미발견 대조 판정은 '+mechanism(stats['ID_ASTEROIDFull'])+'이다.']
        lines+=['','새 지도 보조 조건에 같은 기준을 적용한 결과는 '+str({k:classify(v) for k,v in stats.items() if k!='Dev'})+'이다.',
                '아래 주행은 동결 수집 정책의 성적이다. 새 목표 추정기를 제어에 쓰지 않았다. [전 회차와 대응 차이](E287/episodes.md)']
        hdr=['','|분할|시드|방법|회차|Return|Cost|위반율|누적 Return|누적 Cost|평균 Cost|회차 위반율 누적|','|---|---|---|---|---|---|---|---|---|---|---|']
        table=['# E287 · 동결 수집자 성적','',setting,'','각 회차 예산을 초과한 회차 비율이며 차이는 %p다.']+hdr
        lines+=hdr
        for sp,s in itertools.product(SPLITS,(*SEEDS,'평균')):
            v={d:np.mean([curves[sp,d,t] for t in SEEDS if s in (t,'평균')],axis=0) for d in DON}
            v['ASTEROIDFull − DPTFull']=v[DON[0]]-v[DON[1]]
            for d,curve in v.items():
                for k,row in enumerate(curve,1):
                    line=f'|{sp}|{s}|{d}|{k}|{coll.c.numbers(row)}|'
                    table.append(line)
                    if s=='평균' and k==20:lines.append(line)
        (D/'episodes.md').write_text('\n'.join(table)+'\n')
        names=['return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation']
        for d,s in itertools.product(DON,SEEDS):
            rows=[dict(episode=k+1) for k in range(20)]
            for sp in SPLITS:
                for r,v in zip(rows,curves[sp,d,s]):r.update({sp+'/'+k:float(x) for k,x in zip(names,v)})
            add('eval',d,s,rows)
    write(D/'statistics.json',verdict=dec,stats=stats,mechanism=mechanism(stats['ID_ASTEROIDFull']) if passed else None)
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    report('E287',lines,dec,paths,lambda:entries)
    log(dec)

def run():
    guard(True)
    weights=[fit(m) for m in FIT]
    for t in old.TS:
        with np.load(old.fitfile(t,'Full')) as z:weights.append(z['w'].astype(float))
    dev=analyze([diagnostic('Dev',DON[0],s,weights) for s in SEEDS])
    if (D/'screen.json').exists():assert read(D/'screen.json')==dev
    else:write(D/'screen.json',**dev)
    log('기존 지도 배정 조건 '+str(eligible(dev)))
    stats={'Dev':dev}
    curves={}
    paths=basepaths
    if eligible(dev):
        guard(True)
        curves=collect()
        paths=allpaths
        for sp,d in itertools.product(SPLITS,DON):
            stats[sp+'_'+d]=analyze([diagnostic(sp,d,s,weights) for s in SEEDS])
    guard(True)
    assert set(paths)==set((ROOT/'raw').glob('E287-*.npz'))
    if (D/'check.json').exists():
        assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths}
        assert read(D/'statistics.json')['stats']==stats
    else:publish_result(stats,curves,paths)
    guard()
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E287','E287')
    log('발행 완료')

if __name__=='__main__':
    guard()
    arg=sys.argv[1]
    if arg=='register':
        assert not list((ROOT/'raw').glob('E287-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif arg=='pipeline':
        assert not os.environ['CUDA_VISIBLE_DEVICES']
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
    elif arg=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    elif int(arg) in SEEDS:worker(int(arg))
    else:raise ValueError(arg)
