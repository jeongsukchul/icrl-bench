from bar_frame import *
from shape_publish import package,report

def decide(stats):
    if stats['excess']['hi']<=0:return '기각 · 양의 초과 변화'
    if stats['native']['lo']<=0:return '보류 · 원 좌표 격차 변화 재현 불확실'
    if min(stats[k]['lo'] for k in ('boundary','excess'))>0 and stats['DPT/boundary']['hi']<0:
        if min(*stats['excess']['by'],stats['ID_excess']['avg'],stats['OOD_excess']['avg'])>0:
            return '표시 범위 민감성 우선 통제'
    return '보류 · 표시 범위 초과 변화 기준 미충족'

def publish():
    verify()
    assert len(paths())==162
    banks={}
    for t in ES:
        with np.load(D/(t+'.npz')) as b:banks[t]=dict(b)
    desc=PLAN.read_text().split('## 자료와 규칙')[1].split('## 판정')[0].strip()
    rules='전 정책 [혼합 · 휴리스틱 포함], Truth [정답 참조]. 접두어는 실제 위치, 접미어는 표시 위치다. ID와 OOD는 원 좌표다.'
    curves=['# E313 · 전 회차',desc,rules,'시도 지표는 시도자만, 누적은 전체 세계 기준이다.','',
            '|조건|방법|시드|k|시도 수|시도 성공률 %|시도 Return|누적 성공률 %|누적 Return|평균 Cost|회차 위반율|',
            '|---|---|---|---|---|---|---|---|---|---|---|']
    table=['|조건|방법|1회 성공률 %|2회 내 성공률 %|누적 Return|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|']
    pairs=['# E313 · 대응 차이',rules,desc,'','|조건|대조|단위|평균|95% 구간|52 / 53 / 54|평균 Cost|회차 위반율|','|---|---|---|---|---|---|---|---|']
    methods={}; jobs=[]
    with np.load(src.D/'train.npz') as l:ref=l['y'][:,6];lab=label(l['z'])
    for m in METHODS:
        result=[]
        for s in SEEDS:
            cells=[]
            rows=[{},{}]
            for t,(h,u) in COND.items():
                x=y=banks[h]
                with np.load(dst(s,m,t)) as b:
                    assert b['replay']==18 and b['seed']==s and b['method']==m and b['split']==t and b['manifest']==digest(D/'manifest.json')
                    np.testing.assert_array_equal(b['history'],x['seed'])
                    np.testing.assert_array_equal(b['query'],y['seed'])
                    np.testing.assert_array_equal(b['shown'],frame(x['q'],h,u))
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
                    cells.append(np.stack([100*hit.sum(1),ret.sum(1),100*hit[:,0]],axis=-1))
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
            md,rec=package('E313','Push frame','DPT',m,s,rows,K=2,H=500,history='retain first geometry and response',eval_seed=ES,
                           trials_per_split=256,rules=desc)
            md['job_type']='eval'
            md['id']+='eval'
            md['config'].update(comparison_suite='push_frame',comparison_variable='display_translation',training_budget='frozen E306')
            jobs.append((md,rec))
        methods[m]=np.stack(result).reshape(3,6,128,2,3).mean(3)
    ix=np.random.default_rng(2027240313).integers(128,size=(10000,128))
    w=np.stack([np.bincount(row,minlength=128) for row in ix])/128
    entries={}
    def add(k,x):
        lo,hi=np.percentile(w@x.mean(0),[2.5,97.5])
        entries[k]=dict(avg=float(x.mean()),lo=float(lo),hi=float(hi),by=x.mean(1).tolist())
        r=entries[k]
        return f"{r['avg']:+.3f}|[{lo:+.3f}, {hi:+.3f}]|"+' / '.join(f'{v:+.3f}' for v in r['by'])
    for i,t in enumerate(COND):
        for m,v in methods.items():
            suc,r,first=v[:,i].mean((0,1))
            table.append(f'|{t}|{m}|{first:.3f}|{suc:.3f}|{r:.4f}|—|—|')
        for m,n in itertools.combinations(METHODS[::-1],2):
            for j,metric in enumerate(('success_pp','return')):
                diff=add(t+'/'+m+'-'+n+'/'+metric,methods[m][:,i,:,j]-methods[n][:,i,:,j])
                pairs.append(f'|{t}|{m}−{n}|{metric}|{diff}|—|—|')
    diagnostic=['|방법|변화 %p|평균|95% 구간|52 / 53 / 54|','|---|---|---|---|---|']
    for m,v in [('main',methods['FMMode']-methods['DPT']),*methods.items()]:
        mid,outside,inner,outer,low,center=np.moveaxis(v[:,:,:,0],1,0)
        inside=((mid-inner)+(center-low))/2
        boundary=((outer-mid)+(outside-center))/2
        for k,x in dict(native=outside-mid,inside=inside,boundary=boundary,excess=boundary-inside,
                         ID_excess=outer-2*mid+inner,OOD_excess=outside-2*center+low).items():
            row=add(k if m=='main' else m+'/'+k,x)
            diagnostic.append(f'|{m}|{k}|{row}|')
    for m in ('Nearest','Truth'):
        for k in ('inside','boundary','excess','ID_excess','OOD_excess'):
            assert entries[m+'/'+k]['by']==[0,0,0]
    verdict=decide(entries)
    lines=['# E313 · Push Bar 표시 좌표와 실행 위치','',verdict,'',desc,'',rules,
          'main은 FMMode−DPT의 두 시도 내 성공률 격차다. native는 원 좌표 OOD−ID. [휴리스틱] 물리 위치 동률 평균으로 inside는 중간−안쪽, boundary는 바깥−중간, 주대조 excess는 boundary−inside다. 3개 고정 시드, 128쌍 대응 재표집 1만 회.',
          '[전 회차](E313/episodes.md) · [대응 차이](E313/contrasts.md)','',*diagnostic,'',*table,'']
    for t in COND:
        for m in ('DPT','ASTEROID','Point','GaussianMode'):
            r=entries[t+'/FMMode-'+m+'/success_pp']
            lines.append(f"- {t} FMMode−{m} {r['avg']:+.3f}%p [{r['lo']:+.3f}, {r['hi']:+.3f}]")
    guard()
    write(D/'statistics.json',**entries)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E313',lines,verdict,paths(),lambda:jobs)
    log(verdict)
