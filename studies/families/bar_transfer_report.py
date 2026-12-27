from bar_new import *
from shape_publish import package,report
def publish():
    verify()
    assert set((ROOT/'raw').glob('E303-*.npz'))==set(paths())
    description=PLAN.read_text().split('## 자료와 규칙')[1].split('## 판단')[0].strip()
    data={}
    jobs=[]
    fallback=[]
    curves=['# E303 · K2 전 회차 · 전 방법 [혼합 · 휴리스틱 포함]',description,'',
        '|분할|방법|시드|k|시도 수|시도 성공률 %|시도 Return|누적 성공률 %|누적 Return|평균 Cost|위반율|',
        '|---|---|---|---|---|---|---|---|---|---|---|']
    for s,m in itertools.product(SEEDS,METHODS):
        rows=[{},{}]
        fam=m if m in METHODS[:4] else 'Joint'
        shift,outward=rules(s)
        for sp in SPLITS:
            with np.load(dst(s,m,sp)) as b,np.load(D/(sp+'.npz')) as bank:
                assert b['seed']==s and b['split']==sp and b['method']==m
                assert b['manifest']==digest(D/'manifest.json') and b['model']==digest(OLD/f'{fam}-{s}.pt')
                assert b['bank']==digest(D/(sp+'.npz')) and np.array_equal(bank['seed'],b['world'])
                a=b['choice']
                z=b['estimate']
                assert a.shape==(256,2) and np.isfinite(z).all() and np.isfinite(b['gradient']).all()
                assert (a[:,0]>=0).all() and (a<13).all() and (a>=-1).all()
                active=a>=0
                assert np.array_equal(active,b['active'])
                p=dist(a,m,shift,outward)
                np.testing.assert_array_equal(p,b['prob'])
                np.testing.assert_allclose(p.sum(2),active)
                hit=np.einsum('nka,na->nk',p,bank['hit'])
                ret=np.einsum('nka,na->nk',p,bank['ret'])
                np.testing.assert_allclose(hit,b['success'])
                np.testing.assert_allclose(ret,b['returns'],atol=1e-8)
                assert np.array_equal(a[:,1]<0,hit[:,0])
                succ=hit.cumsum(1)
                total=ret.cumsum(1)
                assert np.isfinite(total).all() and succ.max()<=1+1e-10
                if m not in METHODS[:2]:
                    idx=np.abs(z[:,:,None]-GRID/.162).argmin(-1)
                    assert np.array_equal(idx[active],a[active])
                if m in METHODS[4:]:
                    with np.load(dst(s,'Joint',sp)) as ref:
                        np.testing.assert_array_equal(ref['choice'][:,0],a[:,0])
                        np.testing.assert_array_equal(ref['estimate'][:,0],z[:,0])
                        mask=active[:,1]
                        np.testing.assert_allclose(np.clip(ref['estimate'][mask,1]-.1*b['gradient'][mask,1],-1,1),z[mask,1],atol=1e-6)
                        if m=='TrainShift':
                            with np.load(D/f'calibration-{s}.npz') as c:
                                bins=np.unique(c['actions'][:,:,1])
                                empty=np.setdiff1d(np.arange(13),bins)
                                fallback.append(f"- {sp} s{s} 미관측 칸 {empty.tolist()}, 제자리 대체 {np.isin(a[mask,1],empty).sum()}/{mask.sum()}")
                data[s,m,sp]=(100*succ,total)
                for k in range(2):
                    h=active[:,k]
                    assert h.any()
                    score,ok=ret[h,k].mean(),hit[h,k].mean()*100
                    r,sr=total[:,k].mean(),succ[:,k].mean()*100
                    rows[k].update({sp+'/'+key:float(value) for key,value in dict(episode=k+1,attempts=h.sum(),success=ok,
                        **{'return':score},cumulative_success=sr,cumulative_return=r).items()})
                    curves.append(f'|{sp}|{m}|{s}|{k+1}|{h.sum()}|{ok:.3f}|{score:.4f}|{sr:.3f}|{r:.4f}|—|—|')
        md,records=package('E303','Push transfer','TrainShift',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                       trials_per_split=256,rules=description)
        md['job_type']='eval'
        md['config'].update(comparison_suite='push_transfer',comparison_variable='guidance_assignment',training_budget='frozen E301 attempt 2, no updates')
        jobs.append((md,records))
    def arr(sp,m,i,k=1):return np.stack([data[s,m,sp][i][:,k] for s in SEEDS])
    entries={}
    table=['|분할|방법|1회 성공률 %|2회 내 성공률 %|누적 Return|평균 Cost|위반율|','|---|---|---|---|---|---|---|']
    pairs=['# E303 · 대응 차이 · 전 방법 [혼합 · 휴리스틱 포함]',description,'','|분할|대조|지표|평균|95% 구간|52 / 53 / 54|평균 Cost|위반율|','|---|---|---|---|---|---|---|---|']
    ix={t:np.random.default_rng(2026750303+j).integers(256,size=(10000,256)) for j,t in enumerate(SPLITS)}
    for sp in (*SPLITS,'Mix'):
        weights={'ID':.75,'OOD':.25} if sp=='Mix' else {sp:1.}
        for m in METHODS:
            first,r2,r=[sum(w*arr(t,m,i,k).mean() for t,w in weights.items()) for i,k in [(0,0),(0,1),(1,1)]]
            table.append(f'|{sp}|{m}|{first:.3f}|{r2:.3f}|{r:.4f}|—|—|')
        for a,b in itertools.combinations(METHODS[::-1],2):
            for i,metric in enumerate(('success_pp','return')):
                values={t:arr(t,a,i)-arr(t,b,i) for t in weights}
                seed=sum(w*values[t].mean(1) for t,w in weights.items())
                lo,hi=np.quantile(sum(w*values[t].mean(0)[ix[t]].mean(1) for t,w in weights.items()),[.025,.975])
                key=f'{sp}/{a}-{b}/{metric}'
                entries[key]=dict(mean=float(seed.mean()),lo=float(lo),hi=float(hi),seeds=seed.tolist())
                series=' / '.join(f'{u:+.4f}' for u in seed)
                pairs.append(f'|{sp}|{a}−{b}|{metric}|{seed.mean():+.4f}|[{lo:+.4f}, {hi:+.4f}]|{series}|—|—|')
    def gap(m,sp='Mix'):return entries[sp+'/Guided-'+m+'/success_pp']
    g=gap('TrainShift')
    ok=g['mean']>=5 and g['lo']>0 and min(g['seeds'])>0 and min(gap('TrainShift',t)['mean'] for t in SPLITS)>0 and min(gap(m)['lo'] for m in ('Joint','Outward'))>0
    verdict='추가 가치 후보 · 독립 과제 전이 검토' if ok else '미달 · 5%p 실용 크기 미달' if g['hi']<5 else '보류 · 관측 보정의 추가 가치 기준 미충족'
    lines=['# E303 · Push Bar 독립 세계에서 관측 보정과 고정 이동 비교','',verdict,'',
        '혼합 2회 내 성공률 Guided−TrainShift가 주대조다. 개별 시도는 시도자 기준이며 누적값은 전체 기준이다. [전 회차](E303/episodes.md) · [모든 대응 차이](E303/contrasts.md)','',
        description,'','전 방법 [혼합 · 휴리스틱 포함]','',*table,'','고정 학습 시드 평균 뒤 각 층에서 세계 대응 재표집 1만 회. 혼합 2회 내 성공률 차이와 95% 구간.']
    for m in METHODS[:-1]:
        v=gap(m)
        lines.append(f"- Guided−{m} {v['mean']:+.3f}%p [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    lines.extend(['','[휴리스틱] TrainShift 훈련 빈칸 대체 내역',*fallback,'','로컬 W&B eval의 ID·OOD/cumulative_success 및 cumulative_return.'])
    write(D/'statistics.json',**entries)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E303',lines,verdict,paths(),lambda:jobs)
    log(verdict)
