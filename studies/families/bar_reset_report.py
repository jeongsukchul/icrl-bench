from bar_reset import *
from shape_publish import package,report

def decide(stats):
    def signed(k,sign):
        t=stats[k]
        return min([t['lo'] if sign==1 else -t['hi'],*(sign*v for v in t['by'])])>0
    if min(stats[k]['lo'] for k in ('native','action'))<=0:return '보류 · 행동 변화 방향 재현 기준 미충족'
    if signed('query_minus_history',1) and min(stats[t]['avg'] for t in ('Q1','Q2'))>0:return '질의 위치 우선'
    if signed('query_minus_history',-1) and min(stats[t]['avg'] for t in ('H1','H2'))>0:return '첫 이력 우선'
    return '보류 · 질의와 첫 이력 기여 구별 불확실'

def publish():
    verify()
    assert len(paths())==108
    banks={}
    for t in ES:
        with np.load(D/(t+'.npz')) as b:banks[t]=dict(b)
    paired=~(banks['ID']['hit'][:,6]|banks['OOD']['hit'][:,6])
    desc=PLAN.read_text().split('## 자료와 규칙')[1].split('## 판정')[0].strip()
    rules='전 정책 [혼합 · 휴리스틱 포함], Truth [정답 참조]. 첫 글자가 이력, 마지막이 현재 위치다. ID와 OOD는 두 시도 동일 위치 조건이다.'
    curves=['# E312 · 전 회차',desc,rules,'시도 지표는 시도자만, 누적은 전체 세계 기준이다.','',
            '|조건|방법|시드|k|시도 수|시도 성공률 %|시도 Return|누적 성공률 %|누적 Return|평균 Cost|회차 위반율|',
            '|---|---|---|---|---|---|---|---|---|---|---|']
    table=['|조건|방법|1회 성공률 %|2회 내 성공률 %|누적 Return|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|']
    pairs=['# E312 · 대응 차이',rules,desc,'','|조건|대조|단위|평균|95% 구간|52 / 53 / 54|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|---|']
    methods={}; jobs=[]
    with np.load(src.D/'train.npz') as l:ref=l['y'][:,6];lab=label(l['z'])
    for m in METHODS:
        result=[]
        for s in SEEDS:
            cells=[]
            rows=[{},{}]
            for t,(h,u) in COND.items():
                x,y=banks[h],banks[u]
                with np.load(dst(s,m,t)) as b:
                    assert b['replay']==18 and b['seed']==s and b['method']==m and b['split']==t and b['manifest']==digest(D/'manifest.json')
                    np.testing.assert_array_equal(b['history'],x['seed'])
                    np.testing.assert_array_equal(b['query'],y['seed'])
                    a=b['choice']; j=a[:,1]; valid=j>=0
                    assert np.all(a[:,0]==6) and j.min()>=-1 and j.max()<13
                    np.testing.assert_array_equal(~valid,x['hit'][:,6])
                    z=b['samples']
                    assert np.isfinite(z).all()
                    if m not in ('DPT','ASTEROID'):
                        if m=='Truth':pred=label(x['z'])
                        elif m=='Nearest':
                            diff=(ref[None]-x['y'][:,None,6])/[.2,.2,1,1]
                            pred=lab[(diff**2).sum(2).argmin(1)]
                        elif m in ('FMMode','GaussianMode'):pred=mode(z)
                        elif m=='FMMean':pred=label(z.mean(1))
                        else:pred=label(z[:,0])
                        np.testing.assert_array_equal(j[valid],pred[valid])
                    if m in ('FMMean','FMOne'):
                        with np.load(dst(s,'FMMode',t)) as other:np.testing.assert_array_equal(z,other['samples'])
                    def get(key):
                        return np.stack([(src.dist(a)[:,idx]*bank[key]).sum(1) for idx,bank in enumerate((x,y))],1)
                    hit=get('hit');ret=get('ret')
                    np.testing.assert_array_equal(hit,b['success'])
                    np.testing.assert_allclose(ret,b['returns'])
                    eq=50*paired*sum(v['hit'][np.arange(256),j].astype(float) for v in banks.values())
                    cells.append(np.stack([100*hit.sum(1),ret.sum(1),eq,100*hit[:,0]],axis=-1))
                    for k in (0,1):
                        active=a[:,k]>=0
                        ok=100*hit[active,k].mean()
                        r=ret[active,k].mean()
                        suc=100*hit[:,:k+1].sum(1).mean()
                        total=ret[:,:k+1].sum(1).mean()
                        rows[k].update({t+'/'+key:float(v) for key,v in dict(episode=k+1,attempts=active.sum(),success=ok,
                          **{'return':r},cumulative_success=suc,cumulative_return=total).items()})
                        curves.append(f'|{t}|{m}|{s}|{k+1}|{active.sum()}|{ok:.3f}|{r:.4f}|{suc:.3f}|{total:.4f}|—|—|')
            result.append(np.stack(cells))
            md,rec=package('E312','Push reset','DPT',m,s,rows,K=2,H=500,history='retain first geometry and response',eval_seed=ES,
                           trials_per_split=256,rules=desc)
            md['job_type']='eval'
            md['id']+='eval'
            md['config'].update(comparison_suite='push_reset',comparison_variable='history_or_query',training_budget='frozen E306')
            jobs.append((md,rec))
        methods[m]=np.stack(result).reshape(3,4,128,2,4).mean(3)
    ix=np.random.default_rng(2027200312).integers(128,size=(10000,128))
    w=np.stack([np.bincount(row,minlength=128) for row in ix])/128
    entries={}
    def add(k,x):
        lo,hi=np.percentile(w@x.mean(0),[2.5,97.5])
        entries[k]=dict(avg=float(x.mean()),lo=float(lo),hi=float(hi),by=x.mean(1).tolist())
        r=entries[k]
        return f"{r['avg']:+.3f}|[{lo:+.3f}, {hi:+.3f}]|"+' / '.join(f'{v:+.3f}' for v in r['by'])
    for i,t in enumerate(COND):
        for m,v in methods.items():
            suc,r,eq,first=v[:,i].mean((0,1))
            table.append(f'|{t}|{m}|{first:.3f}|{suc:.3f}|{r:.4f}|—|—|')
        for m,n in itertools.combinations(METHODS[::-1],2):
            for j,metric in enumerate(('success_pp','return')):
                diff=add(t+'/'+m+'-'+n+'/'+metric,methods[m][:,i,:,j]-methods[n][:,i,:,j])
                pairs.append(f'|{t}|{m}−{n}|{metric}|{diff}|—|—|')
    diagnostic=['|격차 변화 %p|평균|95% 구간|52 / 53 / 54|','|---|---|---|---|']
    for m,v in [('main',methods['FMMode']-methods['DPT']),*methods.items()]:
        a,b,c,d=np.moveaxis(v[:,:,:,2],1,0)
        q=(b-a+d-c)/2
        h=(c-a+d-b)/2
        np.testing.assert_array_equal(q-h,b-c)
        for k,x in dict(native=v[:,3,:,0]-v[:,0,:,0],action=d-a,query=q,history=h,query_minus_history=q-h,
                         Q1=b-a,Q2=d-c,H1=c-a,H2=d-b).items():
            row=add(k if m=='main' else m+'/'+k,x)
            if m=='main':diagnostic.append(f'|{k}|{row}|')
    assert entries['Truth/query']['avg']==entries['Truth/history']['avg']==entries['Nearest/query']['avg']==0
    verdict=decide(entries)
    lines=['# E312 · Push Bar 첫 이력과 현재 위치','',verdict,'',desc,'',rules,
          '주대조는 FMMode−DPT의 질의 기여에서 첫 이력 기여를 뺀 값이다. [정답 참조] [휴리스틱] 양쪽 첫 실패 '+str(paired.sum())+'건에서 선택 칸을 두 환경 동률로 채점하고 나머지는 0으로 포함했다. [휴리스틱] 교체 순서 동률 평균. native는 실제 OOD−ID 격차 변화, action은 동률 채점 격차 변화다. 고정 시드 3개, 128쌍 대응 재표집 1만 회.',
          '[전 회차](E312/episodes.md) · [대응 차이](E312/contrasts.md)','',*diagnostic,'',*table,'']
    for t in COND:
        for m in ('DPT','ASTEROID','Point','GaussianMode'):
            r=entries[t+'/FMMode-'+m+'/success_pp']
            lines.append(f"- {t} FMMode−{m} {r['avg']:+.3f}%p [{r['lo']:+.3f}, {r['hi']:+.3f}]")
    guard()
    write(D/'statistics.json',**entries)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E312',lines,verdict,paths(),lambda:jobs)
    log(verdict)
