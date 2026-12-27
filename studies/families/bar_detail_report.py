from bar_detail import *
from shape_publish import package,report

def decision(r,coverage):
    if min(coverage.values())<96 or r['OOD/real']['lo']<=0:
        return '보류 · 공통 실패 쌍 또는 실제 일치 효과 부족'
    h=r['OOD/primary']
    if h['mean']>=5 and min(h['lo'],r['OOD/L5']['mean'],r['OOD/L7']['mean'],r['ID/primary']['mean'])>0:
        return '지지 · 접촉 일치 이득에 세부 반응이 실용적으로 기여'
    if h['hi']<5:return '기각 · 접촉 일치 이득 중 세부 반응의 5%p 기여'
    return '보류 · 접촉 일치 이득의 세부 반응 기여 불확실'

def publish():
    verify()
    desc=PLAN.read_text().split('## 자료와 규칙')[1].split('## 판정')[0].strip()
    rules='전 정책 [혼합 · 휴리스틱 포함]. [정답 참조] 시뮬레이터 기하 사용. 분할·관측 조건·첫 접촉 칸 순서다. 시도별 값은 시도자 기준, 누적은 전체 세계 기준.'
    curves=['# E320 · 전 회차',rules,desc,'','|분할|방법|시드|k|시도 수|성공률 %|Return|누적 성공률 %|누적 Return|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|---|---|---|---|']
    pairs=['# E320 · 대응 대조',rules,desc,'','|분할|대조|평균|95% 구간|78 / 79 / 80 / 81 / 82 / 83|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|']
    table=['|분할|방법|1회 성공률 %|2회 내 성공률 %|누적 Return|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|']
    jobs=[];data={};stats={}
    banks={};twins={};coverage={}
    for t in SPLITS:
        with np.load(D/(t+'.npz')) as b:
            banks[t]=dict(b)
            x=b['z']
            assert np.all(np.sign(x[::2])==np.sign(x[1::2]))
            assert np.all((abs(x)>=.625)==(np.arange(256)//2%2==1))
            np.testing.assert_array_equal(b['q'][::2],b['q'][1::2])
            eligible=~b['hit'][:,5:8].reshape(128,6).any(1)
            coverage[t]=int(eligible.sum())
            twins[t]=np.arange(256)^np.repeat(eligible,2).astype(int)
    for s in SEEDS:
        with np.load(dst(s)) as b,np.load(source(316,s)) as orig:
            assert b['seed']==s and b['signature']==digest(INPUT)
            assert ('V100' if s<81 else 'A6000') in str(b['name'])
            for m in METHODS:
                np.testing.assert_allclose(b[m+'_ref'],orig[m+'_logits'],rtol=1e-5,atol=1e-4)
                pred=b[m+'_logits']
                assert pred.shape==(3,512,13) and np.isfinite(pred).all()
                rows=[{},{}]
                for pos,sp in enumerate(SPLITS):
                  for cond,c in itertools.product(CONDITIONS,(5,6,7)):
                    bank=banks[sp]
                    t=f'{sp}/{cond}/{c}'
                    a=pred[c-5,pos*256:(pos+1)*256].argmax(1)
                    active=~bank['hit'][:,c]
                    def score(k):
                        w=np.arange(256)
                        act=bank[k][w,a].astype(float)
                        if cond=='Random':act=(act+bank[k][w,a[twins[sp]]])/2
                        return np.stack([bank[k][:,c],active*act],1)
                    hit=100.*score('hit');ret=score('ret')
                    data[sp,cond,c,s,m]=np.stack([hit.sum(1),ret.sum(1),hit[:,0]],1)
                    for k in range(2):
                        keep=active if k else np.ones_like(active)
                        ok=hit[keep,k].mean();r=ret[keep,k].mean()
                        total=ret[:,:k+1].sum(1).mean();suc=hit[:,:k+1].sum(1).mean()
                        rows[k].update({t+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=keep.sum(),success=ok,
                            **{'return':r},cumulative_success=suc,cumulative_return=total).items()})
                        curves.append(f'|{t}|{m}|{s}|{k+1}|{keep.sum()}|{ok:.3f}|{r:.4f}|{suc:.3f}|{total:.4f}|—|—|')
                md,rec=package('E320','Push detail','Random',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                    trials_per_split=256,rules=desc,gpu=str(b['name']),eligible=coverage)
                md['job_type']='eval'
                md['id']+='eval'
                md['config'].update(comparison_suite='push_detail',comparison_variable='paired_response',training_budget='frozen E316',updates=0)
                jobs.append((md,rec))
    assert len(data)==504
    diagnostic=['|분할|성공률 차이 %p 또는 _return 누적 차이|평균|95% 구간|V100 평균|A6000 평균|','|---|---|---|---|---|---|']
    for pos,t in enumerate(SPLITS):
        ix=np.random.default_rng(2027470320+pos).integers(128,size=(10000,128))
        counts=np.stack([np.bincount(v,minlength=128) for v in ix])/128
        def add(k,x,diag=False):
            seeds=x.mean(1)
            avg=float(x.mean())
            lo,hi=np.percentile(counts@x.mean(0),[2.5,97.5])
            stats[t+'/'+k]=dict(mean=avg,seeds=seeds.tolist(),lo=float(lo),hi=float(hi))
            series=' / '.join(f'{u:+.3f}' for u in seeds)
            pairs.append(f'|{t}|{k}|{avg:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{series}|—|—|')
            if diag:diagnostic.append(f'|{t}|{k}|{avg:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{seeds[:3].mean():+.3f}|{seeds[3:].mean():+.3f}|')
        v={}
        for cond,c in itertools.product(CONDITIONS,(5,6,7)):
            for m in METHODS:
                v[m,c,cond]=np.stack([data[t,cond,c,s,m] for s in SEEDS]).reshape(6,128,2,3).mean(2)
                ok,r,first=v[m,c,cond].mean((0,1))
                table.append(f'|{t} {cond} {c}|{m}|{first:.3f}|{ok:.3f}|{r:.4f}|—|—|')
            for m,n in itertools.combinations(METHODS[::-1],2):
                for j,key in enumerate(('success_pp','return')):
                    add(f'{cond}/{c}/{m}-{n}/{key}',v[m,c,cond][:,:,j]-v[n,c,cond][:,:,j])
        for j,suffix in enumerate(('','_return')):
            def val(m,c,k):return v[m,c,k][:,:,j]
            def gain(m,c):return val(m,c,'Real')-val(m,c,'Random')
            def L(c,k):
                def fix(i,a):return val('Fix'+str(i),a,k)
                return (fix(6,6)+fix(c,c)-fix(6,c)-fix(c,6))/2
            real=(L(5,'Real')+L(7,'Real'))/2
            random=(L(5,'Random')+L(7,'Random'))/2
            for k,x in [('primary',real-random),('real',real),('residual',random),
                        ('L5',L(5,'Real')-L(5,'Random')),('L7',L(7,'Real')-L(7,'Random')),
                        ('aligned',sum(gain('Fix'+str(c),c) for c in (5,6,7))/3)]:
                add(k+suffix,x,True)
            for m in METHODS:
                for c in (5,6,7):add(f'gain/{m}/{c}'+suffix,gain(m,c))
                add(f'gain/{m}'+suffix,sum(gain(m,c) for c in (5,6,7))/3,True)
    verdict=decision(stats,coverage)
    lines=['# E320 · 첫 접촉 일치 효과와 세부 반응','',verdict,'',desc,'',rules,
        '[전 회차](E320/episodes.md) · [대응 대조](E320/contrasts.md)','',
        f'교체 가능 기하쌍 {coverage}. real과 residual은 Real과 Random에서 학습·평가 위치 일치 효과, primary는 그 차이, L5와 L7은 양옆 각각의 차이. gain은 Real−Random, aligned는 각 위치에 맞춘 Fix의 평균 gain이다. 고정 6시드, 기하쌍 1만 회 재표집.',
        *diagnostic,'',*table,'','W&B eval ID·OOD/조건/칸/cumulative_success 및 cumulative_return.']
    guard()
    write(D/'statistics.json',**stats)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E320',lines,verdict,paths(),lambda:jobs)
    log(verdict)
