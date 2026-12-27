from bar_job import *
from shape_publish import package,report
def publish():
    verify()
    assert set((ROOT/'raw').glob('E301-*.npz'))==set(paths())
    rules=PLAN.read_text().split('## 자료와 규칙')[1].split('## 판단')[0].strip()
    data={}
    jobs=[]
    curves=['# E301 · K2 전 회차 · 전 방법 [혼합 · 휴리스틱 포함]',rules,
        '|분할|방법|시드|k|시도 수|시도 성공률 %|시도 Return|누적 성공률 %|누적 Return|평균 Cost|위반율|',
        '|---|---|---|---|---|---|---|---|---|---|---|']
    for s,m in itertools.product(SEEDS,METHODS):
        rows=[{},{}]
        fam='Joint' if m in ('Guided','Sham') else m
        for sp in SPLITS:
            with np.load(dst(s,m,sp)) as b,np.load(D/(sp+'.npz')) as bank:
                assert b['seed']==s and b['split']==sp and b['method']==m
                assert b['manifest']==digest(D/'manifest.json') and b['model']==digest(D/f'{fam}-{s}.pt')
                assert b['bank']==digest(D/(sp+'.npz'))
                a=b['choice']
                z=b['estimate']
                assert a.shape==(256,2) and np.isfinite(z).all() and np.isfinite(b['gradient']).all()
                assert (a[:,0]>=0).all() and (a<13).all() and (a>=-1).all()
                active=a>=0
                ix=np.arange(256)[:,None]
                hit=bank['hit'][ix,a]&active
                assert np.array_equal(a[:,1]<0,hit[:,0])
                ret=bank['ret'][ix,a]*active
                succ=hit.cumsum(1)
                total=ret.cumsum(1)
                assert np.isfinite(total).all() and succ.max()<=1
                if m not in METHODS[:2]:
                    idx=np.abs(z[:,:,None]-GRID/.162).argmin(-1)
                    assert np.array_equal(idx[active],a[active])
                if m in ('Guided','Sham'):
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
        def pack(kind,curve):
            md,records=package('E301','Push context','FM',m,s,curve,K=2,H=500,history='retain',eval_seed=ES,
                       trials_per_split=256,rules=rules)
            md['job_type']=kind
            md['id']+=kind
            md['config'].update(attempt=2,comparison_suite='push_context',comparison_variable='shared_dynamics_guidance',
                training_budget='1200 x 128',updates=1200)
            jobs.append((md,records))
        pack('eval',rows)
        if m==fam:
            train=read(D/f'{fam}-{s}.json')['logs']
            assert len(train)==24 and train[-1][0]==1200
            pack('train',[dict(update=u,loss=l,dynamics_loss=d) for u,l,d in train])
    def arr(sp,m,i):return np.stack([data[s,m,sp][i][:,1] for s in SEEDS])
    entries={}
    table=['|분할|방법|1회 성공률 %|2회 내 성공률 %|누적 Return|평균 Cost|위반율|','|---|---|---|---|---|---|---|']
    pairs=['# E301 · 대응 차이 · 전 방법 [혼합 · 휴리스틱 포함]',rules,'|분할|대조|지표|평균|95% 구간|52 / 53 / 54|평균 Cost|위반율|','|---|---|---|---|---|---|---|---|']
    for k,sp in enumerate(SPLITS):
        ix=np.random.default_rng(2026640301+k).integers(256,size=(10000,256))
        for m in METHODS:
            first=np.mean([data[s,m,sp][0][:,0].mean() for s in SEEDS])
            table.append(f'|{sp}|{m}|{first:.3f}|{arr(sp,m,0).mean():.3f}|{arr(sp,m,1).mean():.4f}|—|—|')
        for a,b in itertools.combinations(METHODS[::-1],2):
            if a=='Sham' and b=='Guided':a,b=b,a
            for i,metric in enumerate(('success_pp','return')):
                v=arr(sp,a,i)-arr(sp,b,i)
                lo,hi=np.quantile(v.mean(0)[ix].mean(1),[.025,.975])
                seed=v.mean(1)
                key=f'{sp}/{a}-{b}/{metric}'
                entries[key]=dict(mean=float(v.mean()),lo=float(lo),hi=float(hi),seeds=seed.tolist())
                series=' / '.join(f'{u:+.4f}' for u in seed)
                pairs.append(f'|{sp}|{a}−{b}|{metric}|{v.mean():+.4f}|[{lo:+.4f}, {hi:+.4f}]|{series}|—|—|')
    def gap(m,sp='OOD'):return entries[sp+'/Guided-'+m+'/success_pp']
    p=gap('FM')
    ok=p['mean']>=5 and p['lo']>0 and min(p['seeds'])>0 and gap('FM','ID')['mean']>=0 and min(gap(m)['lo'] for m in ('Joint','Sham'))>0
    verdict='결합 효과 후보 · 독립 과제 검토' if ok else '미달 · 5%p 실용 크기 미달' if p['hi']<5 else '보류 · 결합 효과 기준 미충족'
    lines=['# E301 · Push Bar context 공동 학습과 관측 기반 보정','',verdict,'',
        '[첫 시도 무효 및 복구](E301/attempts.md). SCOUT 시뮬레이터를 사용한 통제 실험. 원 논문과 사용자 제공 수치의 직접 재현은 아니다. 시도별 결과는 시도자에 한하며 누적값은 전체 세계 기준이다.',
        '학습 시드 52·53·54. 평가 잡음 2026630301+학습 시드, OOD는 1000 추가. [전 회차](E301/episodes.md) · [모든 대응 차이](E301/contrasts.md)','',
        rules,'','전 방법 [혼합 · 휴리스틱 포함]','',*table,'','고정 학습 시드 평균 후 세계 대응 재표집 1만 회. OOD 2회 내 성공률 차이와 95% 구간.']
    for m in ('FM','Joint','Sham','DPT','ASTEROID'):
        v=gap(m)
        lines.append(f"- Guided−{m} {v['mean']:+.3f}%p [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    lines.append('학습은 로컬 W&B train의 update, loss, dynamics_loss. 평가는 eval의 ID·OOD/cumulative_success 및 cumulative_return.')
    write(D/'statistics.json',**entries)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E301',lines,verdict,paths(),lambda:jobs)
    log(verdict)
