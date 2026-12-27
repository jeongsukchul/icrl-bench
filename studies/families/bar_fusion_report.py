from bar_fusion import *
from shape_publish import package,report

def decision(r):
    x=r['OOD/Fixed40-CmdPair40']
    if x['mean']>=3 and min(x['lo'],r['ID/Fixed40-CmdPair40']['mean'],np.mean(x['seeds'][:4]),np.mean(x['seeds'][4:]),r['OOD/Fixed40-CmdPair50']['lo'],r['OOD/Fixed40-DPTMaskCmd']['lo'])>0:
        return '지지 · 종점과 명령 정책 결합의 추가 성공 이득'
    if x['hi']<3:return '기각 · 종점과 명령 정책 결합의 3%p 추가 성공 이득'
    return '보류 · 종점과 명령 정책 결합의 추가 성공 이득 미확정'

def secondary(r):
    x=r['OOD/Motion-Fixed40']
    if x['mean']>=2 and min(x['lo'],r['ID/Motion-Fixed40']['mean'],np.mean(x['seeds'][:4]),np.mean(x['seeds'][4:]))>0:return '지지'
    return '기각' if x['hi']<2 else '보류'

def combine(e,c,other,xy):
    w=np.clip((np.linalg.norm(xy,axis=1,keepdims=True)-.10)/.16,0,1)
    return dict(Fixed40=.6*e+.4*c,CmdPair40=.6*c+.4*other,CmdPair50=(c+other)/2,
                Motion=(1-w)*e+w*c,Reverse=w*e+(1-w)*c)

def pairing(trace):
    x=trace.reshape(-1,4,2)
    equal=(x[:,:,None,:]==x[:,None,:,:]).all(3)
    same_count=equal.sum(2)-1
    return np.bincount(same_count.ravel(),minlength=4).tolist()

def publish():
    verify()
    desc=PLAN.read_text().split('## 자료와 규칙')[1].split('## 판정')[0].strip()
    rules='전 정책 [혼합 · 휴리스틱 포함]. [정답 참조] 시뮬레이터 기하 사용. 두 분할 모두 첫 접촉 중앙 6. 시도별 값은 시도자 기준, 누적은 전체 세계 기준.'
    curves=['# E365 · 전 회차',rules,desc,'','|분할|방법|시드|k|시도 수|성공률 %|Return|누적 성공률 %|누적 Return|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|---|---|---|---|']
    pairs=['# E365 · 대응 대조',rules,desc,'','|분할|대조|평균|95% 구간|90 / 91 / 92 / 93 / 94 / 95|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|']
    table=['|분할|방법|1회 성공률 %|2회 내 성공률 %|누적 Return|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|']
    jobs=[];data={};stats={}
    counts={};arrays={};banks={}
    with np.load(INPUT) as datafile:
        features=datafile['evaly']
    for j,t in enumerate(SPLITS):
        with np.load(D/(t+'.npz')) as b:banks[t]=dict(b)
        counts[t]=pairing(features[j*1024:(j+1)*1024,4:6])
    for s in SEEDS:
        with np.load(dst(s)) as b,np.load(prev.dst(s)) as old:
            assert b['seed']==s and b['signature']==digest(INPUT)
            assert ('V100' if s<94 else 'A6000') in str(b['name'])
            for m in prev.METHODS:
                ref=old[m+'_logits'][0]
                np.testing.assert_allclose(ref,b[m+'_ref'],atol=1e-4,rtol=1e-5)
                np.testing.assert_array_equal(ref.argmax(1),b[m+'_ref'].argmax(1))
            with np.load(dst(s^1)) as partner:
                assert partner['seed']==(s^1) and partner['signature']==b['signature']
                logits={m:b[m+'_logits'].astype(float) for m in prev.METHODS}
                logits.update(combine(logits['DPTMask'],logits['DPTMaskCmd'],partner['DPTMaskCmd_logits'].astype(float),features[:,:2]))
            assert tuple(logits)==METHODS
            for m,pred in logits.items():
                assert pred.shape==(2048,13) and np.isfinite(pred).all()
                rows=[{},{}]
                for pos,sp in enumerate(SPLITS):
                  for c in (6,):
                    bank=banks[sp]
                    t=sp if c==6 else sp+str(c)
                    a=pred[pos*1024:(pos+1)*1024].argmax(1)
                    active=~bank['hit'][:,c]
                    def score(k):return np.stack([bank[k][:,c],active*bank[k][np.arange(1024),a]],1)
                    hit=100.*score('hit');ret=score('ret')
                    arrays[f'{sp}_{s}_{m}']=np.c_[a,hit,ret,active]
                    data[sp,c,s,m]=np.stack([hit.sum(1),ret.sum(1),hit[:,0]],1)
                    for k in range(2):
                        keep=active if k else np.ones_like(active)
                        ok=hit[keep,k].mean();r=ret[keep,k].mean()
                        total=ret[:,:k+1].sum(1).mean();suc=hit[:,:k+1].sum(1).mean()
                        rows[k].update({t+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=keep.sum(),success=ok,
                            **{'return':r},cumulative_success=suc,cumulative_return=total).items()})
                        curves.append(f'|{t}|{m}|{s}|{k+1}|{keep.sum()}|{ok:.3f}|{r:.4f}|{suc:.3f}|{total:.4f}|—|—|')
                md,rec=package('E365','Push fusion','DPT',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                    trials_per_split=1024,rules=desc,gpu=str(b['name']),source='E363')
                md['job_type']='eval'
                if m.startswith('CmdPair'):md['config']['partner_seed']=s^1
                md['config'].update(comparison_suite='push_fusion',comparison_variable='complementary_history',training_budget='frozen E363, 0 updates')
                jobs.append((md,rec))
    write(D/'outcomes.npz',**arrays)
    diag=['|분할|대조 (%p 또는 누적 Return 차이)|평균|95% 구간|V100|A6000|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|---|']
    for pos,t in enumerate(SPLITS):
        ix=np.random.default_rng(2027780365+pos).integers(256,size=(10000,256))
        w=np.stack([np.bincount(v,minlength=256) for v in ix])/256
        def add(k,x,w,show=False):
            seeds=x.mean(1)
            avg=float(seeds.mean())
            lo,hi=np.percentile(w@x.mean(0),[2.5,97.5])
            stats[t+'/'+k]=dict(mean=avg,seeds=seeds.tolist(),lo=float(lo),hi=float(hi))
            series=' / '.join(f'{u:+.3f}' for u in seeds)
            pairs.append(f'|{t}|{k}|{avg:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{series}|—|—|')
            if show:diag.append(f'|{t}|{k}|{avg:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{seeds[:4].mean():+.3f}|{seeds[4:].mean():+.3f}|—|—|')
        v={}
        for m in METHODS:
            v[m]=np.stack([data[t,6,s,m] for s in SEEDS]).reshape(6,256,4,3).mean(2)
            ok,r,first=v[m].mean((0,1))
            table.append(f'|{t}|{m}|{first:.3f}|{ok:.3f}|{r:.4f}|—|—|')
        shown=[('Fixed40','CmdPair40'),('Fixed40','CmdPair50'),('Fixed40','DPTMaskCmd'),('Fixed40','DPTMask'),
               ('Fixed40','DPT'),('Fixed40','ASTEROID'),('Motion','Fixed40'),('Motion','Reverse')]
        for j,suffix in enumerate(('','_return')):
            for m,n in itertools.combinations(METHODS[::-1],2):
                if (n,m) in shown:m,n=n,m
                add(m+'-'+n+suffix,v[m][:,:,j]-v[n][:,:,j],w,(m,n) in shown)
    verdict=decision(stats)
    lines=['# E365 · Push Bar 공개 변위와 고정 로짓 결합','',verdict,'',desc,'',rules,
           '[전 회차](E365/episodes.md) · [대응 대조](E365/contrasts.md)','',
           '주대조 Fixed40−CmdPair40. OOD 성공률 +3%p 이상과 사전 하한 및 방향 조건. 6시드 고정, 기하 256개 단위 1만 회 재표집.',
           '보조 Motion−Fixed40 성공률 2%p 추가 가치 판정 '+secondary(stats),
           '[정답 참조] [휴리스틱] 각 세계에 가능한 세 짝 중 시간이 일치하는 상대 수 0·1·2·3별 세계 수 '+str(counts)+'. 1·2이면 배정에 따라 분류가 달라진다.',
           'CmdPair50은 시드 쌍당 동일한 선택이다. 시드별 결과를 독립 표본으로 합치지 않는다.',
           '',*diag,'',*table,'','W&B eval ID·OOD/episode, cumulative_success, cumulative_return.']
    write(D/'counts.json',**counts)
    guard()
    write(D/'statistics.json',**stats)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E365',lines,verdict,paths(),lambda:jobs)
    log(verdict)
