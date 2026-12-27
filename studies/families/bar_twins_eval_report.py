from bar_twins import *
from shape_publish import package,report
def publish():
    verify()
    assert set((ROOT/'raw').glob('E304-*.npz'))==set(paths())
    description=PLAN.read_text().split('## 자료와 규칙')[1].split('## 판단')[0].strip()
    data={}
    jobs=[]
    criteria={};signs={}
    curves=['# E304 · K2 전 회차 · 전 방법 [혼합 · 휴리스틱 포함]',description,'',
        '|분할|방법|시드|k|시도 수|시도 성공률 %|시도 Return|누적 성공률 %|누적 Return|평균 Cost|위반율|',
        '|---|---|---|---|---|---|---|---|---|---|---|']
    for s,m in itertools.product(SEEDS,METHODS):
        rows=[{},{}]
        fam=m if m in METHODS[:4] else 'Joint'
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
                assert (a[:,0]==6).all()
                p=dist(a,m)
                if m=='RandomTarget':
                    with np.load(dst(s,'Guided',sp)) as g,np.load(dst(s,'Swap',sp)) as u:
                        p=(g['prob']+u['prob'])/2
                side,eligible=direction(bank['hit'])
                criteria[sp]=eligible
                if m=='Guided':
                    v=b['center_gradient']
                    assert np.isfinite(v).all()
                    signs[sp,s]=50*(1-np.sign(v)*side)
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
                data[s,m,sp]=(100*succ,total)
                for k in range(2):
                    h=active[:,k]
                    assert h.any()
                    score,ok=ret[h,k].mean(),hit[h,k].mean()*100
                    r,sr=total[:,k].mean(),succ[:,k].mean()*100
                    rows[k].update({sp+'/'+key:float(value) for key,value in dict(episode=k+1,attempts=h.sum(),success=ok,
                        **{'return':score},cumulative_success=sr,cumulative_return=r).items()})
                    curves.append(f'|{sp}|{m}|{s}|{k+1}|{h.sum()}|{ok:.3f}|{score:.4f}|{sr:.3f}|{r:.4f}|—|—|')
        md,records=package('E304','Push twins','RandomTarget',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                       trials_per_split=256,rules=description)
        md['job_type']='eval'
        md['config'].update(comparison_suite='push_twins',comparison_variable='gradient_target',training_budget='frozen E301 attempt 2, no updates')
        jobs.append((md,records))
    def arr(sp,m,i,k=1):return np.stack([data[s,m,sp][i][:,k] for s in SEEDS]).reshape(3,128,2).mean(2)
    entries={}
    table=['|분할|방법|1회 성공률 %|2회 내 성공률 %|누적 Return|평균 Cost|위반율|','|---|---|---|---|---|---|---|']
    pairs=['# E304 · 대응 차이 · 전 방법 [혼합 · 휴리스틱 포함]',description,'','|분할|대조|지표|평균|95% 구간|52 / 53 / 54|평균 Cost|위반율|','|---|---|---|---|---|---|---|---|']
    signs_table=[]
    for t in SPLITS:
        mask=criteria[t]
        if mask.any():
            sign=[signs[t,s][mask.repeat(2)].mean() for s in SEEDS]
            signs_table.append(f"- {t} {mask.sum()}/128쌍. z=0에서 수정 방향 적중률 {np.mean(sign):.3f}% (52·53·54 각각 "+', '.join(f'{u:.3f}%' for u in sign)+')')
        else:signs_table.append(f'- {t} 0/128쌍, 산출 불가')
    for subidx,sub in enumerate(['Opposite','All']):
        subset={t:criteria[t] if sub=='Opposite' else np.ones(128,bool) for t in SPLITS}
        counts={}
        for j,t in enumerate(SPLITS):
            n=int(subset[t].sum())
            if n:
                ix=np.random.default_rng(2026840304+2*subidx+j).integers(n,size=(10000,n))
                counts[t]=np.stack([np.bincount(x,minlength=n) for x in ix])/n
        for sp in (*SPLITS,'Mix'):
            tags=SPLITS if sp=='Mix' else [sp]
            if any(t not in counts for t in tags):continue
            for m in METHODS:
                first,r2,r=[np.mean([arr(t,m,i,k)[:,subset[t]].mean() for t in tags]) for i,k in [(0,0),(0,1),(1,1)]]
                table.append(f'|{sub}/{sp}|{m}|{first:.3f}|{r2:.3f}|{r:.4f}|—|—|')
            for a,b in itertools.combinations(METHODS[::-1],2):
                for i,metric in enumerate(('success_pp','return')):
                    values={t:(arr(t,a,i)-arr(t,b,i))[:,subset[t]] for t in tags}
                    seed=np.mean([v.mean(1) for v in values.values()],axis=0)
                    lo,hi=np.quantile(np.mean([counts[t]@values[t].mean(0) for t in tags],axis=0),[.025,.975])
                    key=f'{sub}/{sp}/{a}-{b}/{metric}'
                    entries[key]=dict(mean=float(seed.mean()),lo=float(lo),hi=float(hi),seeds=seed.tolist())
                    series=' / '.join(f'{u:+.4f}' for u in seed)
                    pairs.append(f'|{sub}/{sp}|{a}−{b}|{metric}|{seed.mean():+.4f}|[{lo:+.4f}, {hi:+.4f}]|{series}|—|—|')
    def gap(m,sp='Mix',sub='Opposite'):return entries[sub+'/'+sp+'/Guided-'+m+'/success_pp']
    if min(v.sum() for v in criteria.values())<48:
        verdict='보류 · 반대 방향 대조 쌍 부족'
    else:
        g=gap('RandomTarget')
        ok=g['mean']>=5 and min(g['lo'],*g['seeds'],*[gap('RandomTarget',t)['mean'] for t in SPLITS],gap('Joint',sub='All')['lo'])>0
        verdict='개별 반응의 추가 가치 후보' if ok else '미달 · 5%p 실용 크기 미달' if g['hi']<5 else '보류 · 개별 반응의 추가 가치 기준 미충족'
    lines=['# E304 · Push Bar 좌우 대응 세계의 반응 교체','',verdict,'',
        'Opposite는 [정답 참조] 반대 방향으로만 성공 가능한 쌍이다. All은 전체 세계다. Mix는 분할 동률 평균이다. 시도별 점수는 시도자만, 누적은 전체를 포함한다. [전 회차](E304/episodes.md) · [대응 차이](E304/contrasts.md)','',
        description,'','전 방법 [혼합 · 휴리스틱 포함]','',*signs_table,'','시드 평균 후 분할별 쌍 대응 재표집 1만 회, 95% 구간. 주대조는 Opposite에서 Guided−RandomTarget이다.']
    for sub in ['Opposite','All']:
        if sub=='Opposite' and not all(v.any() for v in criteria.values()):continue
        for m in ('RandomTarget','Joint','Outward','DPT','ASTEROID','FM'):
            v=gap(m,sub=sub)
            lines.append(f"- {sub} Guided−{m} {v['mean']:+.3f}%p [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    lines+=['',*table,'','로컬 W&B eval ID·OOD/cumulative_success 및 cumulative_return은 전체 세계 기준이다.']
    write(D/'statistics.json',**entries)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E304',lines,verdict,paths(),lambda:jobs)
    log(verdict)
