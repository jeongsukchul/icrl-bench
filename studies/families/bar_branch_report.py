from bar_branch import *
from shape_publish import package,report

def decision(r):
    h=r['OOD/primary']
    u,v=np.array(h['seeds']).reshape(2,3).mean(1)
    if (h['mean']>=5 and min(h['lo'],u,v,r['ID/primary']['mean'],r['OOD/near']['mean'],
                             -r['OOD/far']['mean'],r['OOD/interaction']['lo'])>0):
        return '지지 · 마지막 수집의 위치 일치 효과'
    if h['hi']<5:return '기각 · 마지막 수집의 5%p 개선 가설'
    return '보류 · 마지막 수집의 위치 일치 기준 미충족'

def publish():
    verify()
    desc=PLAN.read_text().split('## 자료와 규칙')[1].split('## 판정')[0].strip()
    rules='전 정책 [혼합 · 휴리스틱 포함]. [정답 참조] 시뮬레이터 기하 사용. ID·OOD 단독 표기는 중앙 6, 뒤 숫자는 접촉 칸. 시도별 값은 시도자 기준, 누적은 전체 세계 기준.'
    curves=['# E317 · 전 회차',rules,desc,'','|분할|방법|시드|k|시도 수|성공률 %|Return|누적 성공률 %|누적 Return|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|---|---|---|---|']
    pairs=['# E317 · 대응 대조',rules,desc,'','|분할|대조|평균|95% 구간|84 / 85 / 86 / 87 / 88 / 89|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|']
    table=['|분할|방법|1회 성공률 %|2회 내 성공률 %|누적 Return|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|']
    jobs=[];data={};stats={}
    budget=['|시드|방법|학생 전이(공유 포함)|두 번째 질의 노출|실제 계산 초|','|---|---|---|---|---|']
    banks={}
    for t in SPLITS:
        with np.load(D/(t+'.npz')) as b:banks[t]=dict(b)
    with np.load(D/'train.npz') as b:lab=label(b['z']);h=b['hit']
    for s in SEEDS:
        with np.load(dst(s)) as b:
            assert b['seed']==s and b['signature']==digest(INPUT)
            assert ('V100' if s<87 else 'A6000') in str(b['name'])
            for m in ('Self','Near','Far'):
                assert b[m+'_branch']==b['ASTEROIDMask_branch'] and len(b[m+'_branch'].item())==64
                np.testing.assert_array_equal(b[m+'_seen'],b['Self_seen'])
                np.testing.assert_array_equal(b[m+'_history'][:2],b['ASTEROIDMask_history'][:2])
                np.testing.assert_array_equal(b[m+'_logs'][:16],b['ASTEROIDMask_logs'][:16])
            np.testing.assert_array_equal(b['Self_history'],b['ASTEROIDMask_history'])
            rng=np.random.default_rng(317000+s)
            side=rng.permutation(np.repeat([-1,1],192))
            np.testing.assert_array_equal(b['side'],side)
            np.testing.assert_array_equal(b['draws'],rng.random((400,128)))
            w,flags,rounds=[b[k] for k in ('batches','flags','rounds')]
            assert w.shape==flags.shape==rounds.shape==(1200,128)
            for m in METHODS:
                z=b[m+'_history']
                direct=m.startswith('DPT')
                assert z.shape==((1 if direct else 3),384) and z.min()>=0 and z.max()<=12
                np.testing.assert_array_equal(z[0],np.full(384,6) if direct else lab)
                assert bool(b[m+'_masked'])==(m not in ('DPT','ASTEROID'))
                if m in ('Near','Far'):np.testing.assert_array_equal(z[2],6+side*(1 if m=='Near' else 2))
                n=np.ones(1200,int) if direct else 1+np.arange(1200)//400
                idx=(rounds*n[:,None]).astype(int)
                actual=w.copy()
                if m in ('Near','Far','Self'):
                    fail=np.flatnonzero(~h[np.arange(384),z[2]])
                    change=(idx==2)&flags&h[w,z[idx,w]]
                    repl=fail[(b['draws']*len(fail)).astype(int)]
                    actual[800:]=np.where(change[800:],repl,w[800:])
                np.testing.assert_array_equal(actual,b[m+'_actual'])
                seen=(flags&~h[actual,z[idx,actual]]).sum(1)
                np.testing.assert_array_equal(seen,b[m+'_seen'])
                logs=b[m+'_logs'];pred=b[m+'_logits']
                assert logs.shape==(24,2) and logs[-1,0]==1200 and pred.shape==(5,512,13)
                assert np.isfinite(logs).all() and np.isfinite(pred).all()
                student=0 if direct else (384 if m in ('Near','Far') else 768)
                budget.append(f"|{s}|{m}|{student}|{seen.sum()}|{float(b[m+'_seconds']):.2f}|")
                rows=[{},{}]
                for pos,sp in enumerate(SPLITS):
                  for c in range(4,9):
                    bank=banks[sp]
                    t=sp if c==6 else sp+str(c)
                    a=pred[c-4,pos*256:(pos+1)*256].argmax(1)
                    active=~bank['hit'][:,c]
                    def score(k):return np.stack([bank[k][:,c],active*bank[k][np.arange(256),a]],1)
                    hit=100.*score('hit');ret=score('ret')
                    data[sp,c,s,m]=np.stack([hit.sum(1),ret.sum(1),hit[:,0]],1)
                    for k in range(2):
                        keep=active if k else np.ones_like(active)
                        ok=hit[keep,k].mean();r=ret[keep,k].mean()
                        total=ret[:,:k+1].sum(1).mean();suc=hit[:,:k+1].sum(1).mean()
                        rows[k].update({t+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=keep.sum(),success=ok,
                            **{'return':r},cumulative_success=suc,cumulative_return=total).items()})
                        curves.append(f'|{t}|{m}|{s}|{k+1}|{keep.sum()}|{ok:.3f}|{r:.4f}|{suc:.3f}|{total:.4f}|—|—|')
                for kind,records in [('train',[dict(update=int(u),loss=l) for u,l in logs]),('eval',rows)]:
                    md,rec=package('E317','Push branch','ASTEROID',m,s,records,K=2,H=500,history='retain',eval_seed=ES,
                        trials_per_split=256,rules=desc,student=student,gpu=str(b['name']))
                    md['job_type']=kind
                    md['id']+=kind
                    md['config'].update(comparison_suite='push_branch',comparison_variable='last_collection',training_budget='384 labels 1200x128',updates=1200)
                    jobs.append((md,rec))
    diagnostic=['|분할|성공률 차이 %p 또는 _return 누적 차이|평균|95% 구간|V100 평균|A6000 평균|','|---|---|---|---|---|---|']
    for pos,t in enumerate(SPLITS):
        ix=np.random.default_rng(2027380317+pos).integers(128,size=(10000,128))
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
        for c in range(4,9):
            for m in METHODS:
                v[m,c]=np.stack([data[t,c,s,m] for s in SEEDS]).reshape(6,128,2,3).mean(2)
                ok,r,first=v[m,c].mean((0,1))
                table.append(f'|{t} {c}|{m}|{first:.3f}|{ok:.3f}|{r:.4f}|—|—|')
            for m,n in itertools.combinations(METHODS[::-1],2):
                for j,key in enumerate(('success_pp','return')):add(f'{c}/{m}-{n}/{key}',v[m,c][:,:,j]-v[n,c][:,:,j])
        for j,suffix in enumerate(('','_return')):
            def val(m,c):return v[m,c][:,:,j]
            def diff(a,b,c=5):return ((val(a,c)-val(b,c))+(val(a,12-c)-val(b,12-c)))/2
            near=diff('Near','Far')
            far=diff('Near','Far',4)
            for key,x in [('primary',diff('Near','Self')),('near',near),('far',far),('interaction',(near-far)/2),
                          ('Self-ASTEROIDMask',diff('Self','ASTEROIDMask')),('Near-DPTMask',diff('Near','DPTMask')),
                          ('Near-ASTEROIDMask',diff('Near','ASTEROIDMask')),('Near-DPT',diff('Near','DPT')),
                          ('Near-ASTEROID',diff('Near','ASTEROID'))]:
                add(key+suffix,x,True)
    verdict=decision(stats)
    lines=['# E317 · Push Bar 마지막 학생 자료 수집 개입','',verdict,'',desc,'',rules,
        '[전 회차](E317/episodes.md) · [대응 대조](E317/contrasts.md)','',
        'primary는 5·7번 Near−Self 평균. near와 far는 각각 5·7과 4·8에서 Near−Far, interaction은 그 차이의 절반. 다른 요약 대조는 5·7 평균. 고정 여섯 시드, 128쌍 대응 재표집 1만 회.','',
        *diagnostic,'',*table,'',*budget,'','W&B train/update·loss, eval ID·OOD/cumulative_success 및 cumulative_return.']
    guard()
    write(D/'statistics.json',**stats)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E317',lines,verdict,paths(),lambda:jobs)
    log(verdict)
