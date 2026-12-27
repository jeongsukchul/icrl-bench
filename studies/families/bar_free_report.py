from bar_free import *
from shape_publish import package,report

def decision(r,coverage):
    if min(coverage.values())<4:return '보류 · 첫 행동 변동 부족'
    h=r['OOD/primary']
    if h['mean']>=5 and min(h['lo'],r['ID/primary']['mean'],r['OOD/budget']['lo'],
                           r['OOD/DPTFirst/Near-DPTMask/success_pp']['mean'],
                           r['OOD/ASTEROIDFirst/Near-DPTMask/success_pp']['mean'])>0:
        return '지지 · 독립 첫 정책에서 Near의 후속 성능 우위'
    if h['hi']<5:return '기각 · 독립 첫 정책에서 Near의 5%p 우위'
    return '보류 · 독립 첫 정책 전이 기준 미충족'

def publish():
    verify()
    desc=PLAN.read_text().split('## 자료와 규칙')[1].split('## 판정')[0].strip()
    rules='전 정책 [혼합 · 휴리스틱 포함]. [정답 참조] 시뮬레이터 기하 사용. 첫 정책 DPTFirst·ASTEROIDFirst는 E316, Own은 E317 단독 실행이다. 시도별 값은 시도자 기준, 누적은 전체 세계 기준.'
    curves=['# E318 · 전 회차',rules,desc,'','|분할|방법|시드|k|시도 수|성공률 %|Return|누적 성공률 %|누적 Return|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|---|---|---|---|']
    pairs=['# E318 · 대응 대조',rules,desc,'','|분할|대조|평균|95% 구간|84 / 85 / 86 / 87 / 88 / 89|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|']
    table=['|분할|방법|1회 성공률 %|2회 내 성공률 %|누적 Return|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|']
    jobs=[];data={};stats={}
    contacts=['# E318 · 첫 접촉 분포',rules,desc,'','|분할|첫 정책|후속|시드|사용 칸 수|0~12번 횟수|','|---|---|---|---|---|---|']
    coverage={t+'/'+k:0 for t in SPLITS for k in CONDITIONS[:2]}
    banks={}
    for t in SPLITS:
        with np.load(D/(t+'.npz')) as b:banks[t]=dict(b)
    for s in SEEDS:
        with np.load(dst(s)) as b:
            assert b['seed']==s and b['signature']==digest(INPUT)
            assert ('V100' if s<87 else 'A6000') in str(b['name'])
            for e in (316,317):
                with np.load(source(e,s)) as a:
                    for m in (('DPT','ASTEROID') if e==316 else METHODS):
                        np.testing.assert_allclose(b[f'{e}_{m}_ref'],a[m+'_logits'][e-315],atol=1e-4,rtol=1e-5)
                        first=b[f'{e}_{m}_first']
                        assert first.shape==(512,13) and np.isfinite(first).all()
            for m in METHODS:
                pred=b[m+'_logits']
                assert pred.shape==(3,512,13) and np.isfinite(pred).all()
                rows=[{},{}]
                for pos,sp in enumerate(SPLITS):
                  for idx,c in enumerate(CONDITIONS):
                    bank=banks[sp]
                    t=sp+'/'+c
                    sl=slice(pos*256,(pos+1)*256)
                    firstkey=('316_DPT','316_ASTEROID','317_'+m)[idx]
                    j=b[firstkey+'_first'][sl].argmax(1)
                    np.testing.assert_array_equal(j[::2],j[1::2])
                    n=len(np.unique(j))
                    if idx<2 and m==METHODS[0]:coverage[t]+=int(n>=2)
                    contacts.append(f"|{sp}|{c}|{m}|{s}|{n}|{np.bincount(j,minlength=13).tolist()}|")
                    a=pred[idx,sl].argmax(1)
                    w=np.arange(256)
                    active=~bank['hit'][w,j]
                    assert active.any()
                    def score(k):return np.stack([bank[k][w,j],active*bank[k][w,a]],1)
                    hit=100.*score('hit');ret=score('ret')
                    data[sp,c,s,m]=np.stack([hit.sum(1),ret.sum(1),hit[:,0]],1)
                    for k in range(2):
                        keep=active if k else np.ones_like(active)
                        ok=hit[keep,k].mean();r=ret[keep,k].mean()
                        total=ret[:,:k+1].sum(1).mean();suc=hit[:,:k+1].sum(1).mean()
                        rows[k].update({t+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=keep.sum(),success=ok,
                            **{'return':r},cumulative_success=suc,cumulative_return=total).items()})
                        curves.append(f'|{t}|{m}|{s}|{k+1}|{keep.sum()}|{ok:.3f}|{r:.4f}|{suc:.3f}|{total:.4f}|—|—|')
                md,rec=package('E318','Push free','DPTMask',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                    trials_per_split=256,rules=desc,donor_seed=s-6,gpu=str(b['name']))
                md['job_type']='eval'
                md['id']+='eval'
                md['config'].update(comparison_suite='push_free',comparison_variable='first_policy',training_budget='frozen E316 and E317',updates=0)
                jobs.append((md,rec))
    diagnostic=['|분할|성공률 차이 %p 또는 _return 누적 차이|평균|95% 구간|V100 평균|A6000 평균|','|---|---|---|---|---|---|']
    for pos,t in enumerate(SPLITS):
        ix=np.random.default_rng(2027410318+pos).integers(128,size=(10000,128))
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
        for c in CONDITIONS:
            for m in METHODS:
                v[m,c]=np.stack([data[t,c,s,m] for s in SEEDS]).reshape(6,128,2,3).mean(2)
                ok,r,first=v[m,c].mean((0,1))
                table.append(f'|{t} {c}|{m}|{first:.3f}|{ok:.3f}|{r:.4f}|—|—|')
            for m,n in itertools.combinations(METHODS[::-1],2):
                for j,key in enumerate(('success_pp','return')):add(f'{c}/{m}-{n}/{key}',v[m,c][:,:,j]-v[n,c][:,:,j])
        for j,suffix in enumerate(('','_return')):
            def diff(a,b):return np.mean([v[a,c][:,:,j]-v[b,c][:,:,j] for c in CONDITIONS[:2]],axis=0)
            for key,m in [('primary','DPTMask'),('budget','Self'),('Near-Far','Far'),('Near-DPT','DPT'),
                          ('Near-ASTEROID','ASTEROID'),('Near-ASTEROIDMask','ASTEROIDMask')]:
                add(key+suffix,diff('Near',m),True)
            add('own'+suffix,v['Near','Own'][:,:,j]-v['DPTMask','Own'][:,:,j],True)
    verdict=decision(stats,coverage)
    lines=['# E318 · 독립 첫 정책에서 후속 행동 비교','',verdict,'',desc,'',rules,
        '[전 회차](E318/episodes.md) · [대응 대조](E318/contrasts.md) · [첫 접촉](E318/contacts.md)','',
        'primary는 Near−DPTMask, budget은 Near−Self. 두 독립 첫 정책 평균이며 own은 E317 단독 Near−DPTMask. 고정 여섯 시드, 128쌍 대응 재표집 1만 회.',
        '두 칸 이상 사용한 시드 수 '+str(coverage),'',*diagnostic,'',*table,'','W&B eval ID·OOD/첫 정책/cumulative_success 및 cumulative_return.']
    (D/'contacts.md').write_text('\n'.join(contacts)+'\n')
    guard()
    write(D/'statistics.json',**stats)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E318',lines,verdict,paths(),lambda:jobs)
    log(verdict)
