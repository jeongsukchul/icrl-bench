"""E285. Offline delayed recall, no policy rollouts, one CPU thread."""
import fcntl, itertools, json, os, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
from prefix_spec import ROOT, REPO, SEEDS, SPLITS, digest, out, raw, write
from main_review_watch import paused
from shape_publish import package, report

D = out(285)
PLAN = REPO/'research/protocols/20261222_delayed_reward.md'
TS = (61,62,63)
DON = ('ASTEROIDFull','DPTFull')
MOD = ('Full','Mask')
JOBS = list(itertools.product(SPLITS,DON,SEEDS))
TRAIN = list(itertools.product(TS,MOD))
ES, BS = 2026125284, 2026151285
read = lambda p: json.loads(p.read_text())
fitfile = lambda t,m: raw(285,t,m,'fit')
testfile = lambda sp,d,s: raw(285,s,d,sp)
order = lambda t: np.random.default_rng(28500+t).integers(768,size=(800,32))

def log(msg):
    msg=time.strftime('%F %T KST | E285 ')+msg
    print(msg,flush=True)
    with (ROOT.parent/'RESEARCH.log').open('a') as f: print(msg,file=f)

def meta():
    paths=[Path(__file__),PLAN,Path(__file__).with_name('shape_publish.py')]
    for e,items in [(282,[('ID',DON[0],s) for s in SEEDS]),(284,JOBS)]:
        check=out(e)/'check.json'
        paths.append(check)
        for sp,d,s in items:
            p=raw(e,s,d,sp)
            assert digest(p)==read(check)['sha256'][p.name]
            paths.append(p)
    return dict(experiment_id='E285',attempt=1,baseline='Mask',comparison_suite='delayed_reward',
        comparison_variable='reward_access',methods=['Full','Mask','Shift','Origin','First'],seeds=list(TS),
        collectors=list(DON),collector_seeds=list(SEEDS),training_budget='768 histories, 800 x 32, 6 fits',
        eval_seed=ES,bootstrap_seed=BS,K=20,H=75,retained_history=True,expected=18,
        evaluation_protocol='E282 ID fit, E284 observed 1-19. Delayed ASTEROID ID primary.',
        tags=['icrl-comparison','E285','offline','delayed_reward'],template='ID OOD goal MSE, paired G B T',
        trigger='6 fits and 12 CPU predictions verified',sha256={str(x.relative_to(REPO)):digest(x) for x in paths})

def guard(full=False):
    if paused(D):raise SystemExit(8)
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')

def data(e,sp,d,s):
    with np.load(raw(e,s,d,sp)) as z:
        x,w,r,l=z['seq'],z['world'],z['reward'],z['length']
        assert z['split']==sp and z['method']==d and z['seed']==s
        if e==284:assert z['eval_seed']==ES
    assert x.shape==(256,1500,34) and w.shape==(256,9,2) and np.isfinite(x).all()
    assert np.isin(x[:,:,-2:],[0,1]).all() and (x[:,:,-1]<=x[:,:,-2]).all()
    assert (x[:,:,-2].sum(1)==20).all() and np.all((l>0)&(l<=75))
    ends=np.nonzero(x[:,:,-2])[1].reshape(256,20)
    np.testing.assert_array_equal(ends+1,l.cumsum(1))
    np.testing.assert_array_equal(r,x[np.arange(256)[:,None],ends,-1])
    n=ends[:,18]+1
    x=x[:,:1425].copy()
    x[np.arange(1425)>=n[:,None]]=0
    assert (x[:,:,-2].sum(1)==19).all()
    return x,n,w,r[:,:19],ends[:,:19]

def net(w,x,n):
    import torch
    import torch.nn.functional as F
    outp=F.linear(x,w[:,:34],w[:,34])
    mask=torch.arange(x.size(1))[None,:]>=n[:,None]
    p=outp[:,:,0].masked_fill(mask,-torch.inf).softmax(1)
    return (outp[:,:,1:]*p[:,:,None]).sum(1)

def fit(x,n,y,t,m):
    import torch
    p=fitfile(t,m)
    torch.manual_seed(t)
    a=torch.nn.Linear(34,3)
    w=torch.cat([a.weight,a.bias[:,None]],1).detach().requires_grad_()
    init=w.detach().numpy().copy()
    rows=order(t)
    if not p.exists():
        X=torch.from_numpy(x.copy() if m=='Mask' else x)
        if m=='Mask':X[:,:,-1]=0
        N,Y=torch.from_numpy(n),torch.from_numpy(y)
        opt=torch.optim.Adam([w],lr=.03)
        losses=[]
        for i,ix in enumerate(rows):
            if i%50==0:guard()
            opt.zero_grad()
            loss=(net(w,X[ix],N[ix])-Y[ix]).square().mean()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        write(p,w=w.detach().numpy(),init=init,order=rows,loss=losses,protocol=digest(PLAN),name=m,seed=t)
        log(f'{m} s{t} 학습 800회 완료')
    with np.load(p) as z:
        assert z['name']==m and z['seed']==t and z['protocol']==digest(PLAN)
        np.testing.assert_array_equal(z['init'],init)
        np.testing.assert_array_equal(z['order'],rows)
        assert z['loss'].shape==(800,) and np.isfinite(z['loss']).all() and np.isfinite(z['w']).all()
        if m=='Mask':np.testing.assert_array_equal(z['w'][:,33],init[:,33])
        return z['w']

def numpy_read(w,x,n):
    # Double precision, independent evaluation without padding.
    def one(v):
        a=v.astype(float)@w[:,:34].T+w[:,34]
        p=np.exp(a[:,0]-a[:,0].max())
        return (p@a[:,1:])/p.sum()
    return np.stack([one(v[:k]) for v,k in zip(x,n)])

def test(weights,sp,d,s,seen):
    import torch
    p=testfile(sp,d,s)
    x,n,w,r,ends=data(284,sp,d,s)
    np.testing.assert_array_equal(w,seen[sp])
    keep=(r[:,:18].sum(1)>0)&(r[:,18]==0)
    first=x[np.arange(256),ends[np.arange(256),r.argmax(1)],29:31].copy()
    first[r.sum(1)==0]=np.nan
    truth=w[:,0]/1.5
    assert np.linalg.norm((first-truth)[keep],axis=1).max(initial=0)<.20001
    meta=dict(keep=keep,first=first,truth=truth,length=n,protocol=digest(PLAN),source=digest(raw(284,s,d,sp)),
              weights=[digest(fitfile(*j)) for j in TRAIN])
    saved=p.exists()
    if saved:
        with np.load(p) as z:
            for key,v in meta.items():np.testing.assert_array_equal(z[key],v)
            preds=z['pred']
    else:preds=np.empty((3,3,256,2))
    for j in range(3):
        xx=x.copy()
        if j==1:xx[:,:,-1]=0
        if j==2:
            xx[np.arange(256)[:,None],ends,-1]=np.roll(r,1,axis=1)
            np.testing.assert_array_equal(xx[:,:,-1].sum(1),r.sum(1))
        for i,t in enumerate(TS):
            a=weights[t,MOD[j==1]]
            if not saved:
                preds[i,j]=net(torch.from_numpy(a),torch.from_numpy(xx),torch.from_numpy(n)).numpy()
            np.testing.assert_allclose(preds[i,j],numpy_read(a,xx,n),atol=2e-5,rtol=1e-5)
    assert np.isfinite(preds).all()
    if not saved:write(p,pred=preds,**meta)
    e=((preds-truth)**2).mean(-1)
    return keep,np.concatenate([e,np.broadcast_to(np.stack([np.square(truth).mean(1),
                 np.square(first-truth).mean(1)]),(3,2,256))],axis=1)

def summary(data,delayed):
    # Collection seed, training seed, method, map. Resample worlds jointly.
    keep=np.stack([a for a,_ in data])
    if not delayed:keep[:]=True
    num=keep.sum(1)
    if not num.min():return dict(n=num.tolist())
    err=np.stack([b for _,b in data])[:,:,:5 if delayed else 4]
    by=np.stack([v[...,k].mean(-1) for v,k in zip(err,keep)])
    gbt=np.stack([err[:,:,1]-err[:,:,0],err[:,:,3]*.5-err[:,:,0],err[:,:,2]-err[:,:,0]],axis=2)
    delta=np.stack([v[...,k].mean(-1) for v,k in zip(gbt,keep)])
    ci=None
    if num.min()>=30:
        idx=np.random.default_rng(BS).integers(256,size=(10000,256))
        samples=sum((v.mean(0)*k)[:,idx].sum(2)/k[idx].sum(1) for v,k in zip(gbt,keep))/3
        ci=np.quantile(samples,[.025,.975],axis=1).T.tolist()
    return dict(n=num.tolist(),mse=by.mean((0,1)).tolist(),cells=by.tolist(),
                diff=delta.mean((0,1)).tolist(),ci=ci,train=delta.mean(0)[:,0].tolist(),
                collector=delta.mean(1)[:,0].tolist())

def decision(a):
    if a.get('ci'):
        (lg,ug),(lb,ub),(lt,ut)=a['ci']
        if a['diff'][0]>=.01 and min(lg,lb,lt,*a['train'],*a['collector'])>0:
            return '실패 뒤 보상 활용 지지 후보'
        if ug<.01:return '명시 보상 추가 이득 확대 중단'
        if ub<=0:return '목표 기억 정확도 미달'
    return '실패 뒤 보상 활용 보류'

def finish(stats,paths):
    verdict=decision(stats['ID_ASTEROIDFull_delayed'])
    rules=('[휴리스틱] 주진단은 18회까지 성공 후 19회 실패한 지도만 고른다. '
           '[휴리스틱] Mask는 훈련과 진단에서 전이 보상을 0으로 만든다. '
           '[휴리스틱] Shift는 평가에서 Full 입력의 19개 종료 보상을 한 회차 뒤로 순환 이동한다. '
           '[휴리스틱] Origin은 채점 시 원점 고정, [휴리스틱] First는 채점 시 첫 성공의 공개 결과 위치다. '
           '[정답 참조] 목표 좌표는 훈련 표적과 채점에만 쓴다.')
    lines=['# E285 · DarkPoint 실패 이후 목표 기억 진단','',verdict,'',
           '기존 이력의 오프라인 진단이다. 정책 성능과 안전 및 분포 추정기 우위는 측정하지 않았다. '
           'E282 ID ASTEROIDFull 768개로 학습, E284 평가 2026125284 ID·OOD 각 256개 지도, '
           '동결 ASTEROIDFull·DPTFull 수집 시드 42·43·44. K20 H75, 공개 이력 유지, 물리와 예산 회차별 복원. '
           '1–19회만 사용했다. 학습 시드 61·62·63, 배치 32, 800회. 개발 자료 재사용.','',rules,'',
           'Full은 공개 전이 전체에 단일 질의 attention을 학습한다. 수집자별 적격 지도가 다르다. '
           '지도 재표집 구간은 학습과 수집 시드를 고정한다. 종료와 시간은 Mask에도 남는다. '
           'Shift는 종료 길이와 모순될 수 있다.','',
           '|분할·수집자·조건|시드별 지도|Full|Mask [휴리스틱]|Shift [혼합 · 휴리스틱 포함]|Origin [휴리스틱]|First [휴리스틱]|G와 95% 구간|',
           '|---|---|---|---|---|---|---|---|']
    cells=['# 목표 xy/1.5 좌표 MSE와 대응 차이','',rules,'',
           '|조건|수집|학습|Full|Mask [휴리스틱]|Shift [혼합 · 휴리스틱 포함]|Origin [휴리스틱]|First [휴리스틱]|G|',
           '|---|---|---|---|---|---|---|---|---|']
    entries=[]
    def add(kind,name,t,rows):
        cfg,_=package('E285','Delayed reward','Mask',name,t,rows,K=20,H=75,retained_history=True,eval_seed=ES)
        cfg['job_type']=kind
        cfg['config'].update(comparison_suite='delayed_reward',comparison_variable='reward_access',
           training_budget='768 histories 800 x 32' if kind=='train' else 'offline, frozen',rules=rules,
           updates=800 if kind=='train' else 0)
        entries.append((cfg,rows))
    for key,a in stats.items():
        if 'mse' not in a:
            lines.append(f"|{key}|{a['n']}|[미확인]|—|—|—|—|—|")
            continue
        bounds=lambda j:('[%.5f, %.5f]'%tuple(a['ci'][j])) if a['ci'] else '[미확인]'
        fmt=lambda v:'|'.join('%.5f'%u for u in v)+('|—' if len(v)==4 else '')
        lines.append(f"|{key}|{a['n']}|{fmt(a['mse'])}|{a['diff'][0]:+.5f} {bounds(0)}|")
        for i,s in enumerate(SEEDS):
            for j,t in enumerate(TS):
                v=a['cells'][i][j]
                cells.append(f'|{key}|{s}|{t}|{fmt(v)}|{v[1]-v[0]:+.6f}|')
        cells.extend(['',key+' · G, B, T '+str(a['diff'])+' · 95% '+str(a['ci'] or '[미확인]'),'',
                      cells[4],cells[5]])
    a=stats['ID_ASTEROIDFull_delayed']
    lines+=['','delayed는 주진단 조건, all은 미발견 지도를 포함한 전체다. G=Mask−Full, B=Origin/2−Full, T=Shift−Full.']
    if 'diff' in a:
        lines+=['',f"ID ASTEROIDFull delayed 주대조 G, B, T {a['diff']}, 95% {a['ci'] or '[미확인]'}. 학습 시드별 G {a['train']}, 수집 번호별 G {a['collector']}."]
    lines+=['','[시드별 대응 차이](E285/cells.md) · train/updates, train/loss 및 diagnostic의 ID·OOD goal_mse와 G.']
    (D/'cells.md').write_text('\n'.join(cells[:-3])+'\n')
    for j,name in enumerate(('Full','Mask','Shift','Origin','First')):
        for k,t in enumerate(TS):
            rows=[]
            for i,s in enumerate(SEEDS):
                row={'collector_seed':s}
                for key,b in stats.items():
                    if 'cells' not in b or j>=len(b['mse']):continue
                    v=b['cells'][i][k]
                    tag=key.replace('_','/')+'/'
                    row.update({tag+'goal_mse':v[j],tag+'G':v[1]-v[0],tag+'n':b['n'][i]})
                rows.append(row)
            add('diagnostic',name,t,rows)
    for t,m in TRAIN:
        with np.load(fitfile(t,m)) as f:
            add('train',m+'Fit',t,[{'train/updates':k+1,'train/loss':float(x)} for k,x in enumerate(f['loss'])])
    write(D/'statistics.json',stats=stats,verdict=verdict)
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    report('E285',lines,verdict,paths,lambda:entries)
    log(verdict)

def run():
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    guard(True)
    seen={}
    for e,sp in [(282,'ID'),(284,'ID'),(284,'OOD')]:
        with np.load(raw(e,42,DON[0],sp)) as f:
            w=f['world']
            assert len(set(map(bytes,w)))==256 and all(set(map(bytes,w)).isdisjoint(map(bytes,v)) for v in seen.values())
            seen['train' if e==282 else sp]=w
    chunks=[data(282,'ID',DON[0],s) for s in SEEDS]
    for a in chunks:np.testing.assert_array_equal(a[2],seen['train'])
    x,n,y=[np.concatenate(v) for v in list(zip(*chunks))[:3]]
    del chunks
    weights={}
    for t,m in TRAIN:
        guard()
        weights[t,m]=fit(x,n,y[:,0]/1.5,t,m)
    del x
    stats={}
    for sp,d in itertools.product(SPLITS,DON):
        data_group=[]
        for s in SEEDS:
            guard()
            data_group.append(test(weights,sp,d,s,seen))
        for flag,label in [(True,'delayed'),(False,'all')]:
            stats[sp+'_'+d+'_'+label]=summary(data_group,flag)
        log(f'{sp} {d} 예측과 별도 실수 정밀도 검산 완료')
    paths=[fitfile(*j) for j in TRAIN]+[testfile(*j) for j in JOBS]
    assert set(paths)==set((ROOT/'raw').glob('E285-*.npz'))
    guard(True)
    if (D/'check.json').exists():
        assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in paths}
        assert read(D/'statistics.json')['stats']==stats
    else:finish(stats,paths)
    guard()
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=240,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E285','E285')
    log('발행 완료')

if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E285-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError(sys.argv)
