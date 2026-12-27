"""Offline checks on all paired cells. Never count seed pairs or episodes as worlds."""
from fixed_trial import *
from results import curves
from commit_report import metrics
from shape_publish import package,report
from length_finish import publish,pending
from itertools import combinations,product
import traceback
def validate(i,c,m):
    data={};devices=set()
    n,k,h=(c[a] for a in ('trials_per_split','K','H'))
    for sp in SPLITS:
        with np.load(out(i)/(sp+'.npz')) as f:world=f['world'];budget=f['budget'] if 'budget' in f else None
        for s in c['seeds']:
            for t in [s]+[x for x in c['seeds'] if x!=s]:
                with np.load(path(i,m,s,t,sp)) as f:x=dict(f)
                assert (x['protocol'],x['split'],x['method'],x['seed'],x['recipient'],x['eval_seed'])==(c['protocol'],sp,m,s,t,c['eval_seed'])
                devices.add(str(x['uuid']))
                np.testing.assert_array_equal(x['world'],world)
                assert x['actions'].shape[:2]==(n,h) and np.isfinite(x['actions']).all()
                assert x['stamp'].shape==(n,) and all(len(z)==64 for z in x['stamp'])
                if t==s:ref=x
                for a in ('actions','stamp'):np.testing.assert_array_equal(x[a],ref[a])
                fields=['reward','success','length']
                if budget is not None:
                    fields.append('cost')
                    np.testing.assert_array_equal(x['budget'],budget)
                    assert np.isfinite(budget).all() and (x['cost']>=0).all()
                for a in fields:
                    assert x[a].shape==(n,k) and np.isfinite(x[a]).all()
                    np.testing.assert_array_equal(x[a][:,0],ref[a][:,0])
                assert np.isin(x['success'],[0,1]).all() and ((x['length']>=1)&(x['length']<=h)).all()
                if i in (242,244,245,246):np.testing.assert_array_equal(x['success'],x['reward'])
                data[s,t,sp]=metrics(x)
    assert len(devices)==1
    return data
def aggregate(data,sp,same):
    rows=[v for (s,t,b),v in data.items() if (s==t)==same and sp==b]
    assert len(rows)==(3 if same else 6)
    return {a:np.mean([v[a] for v in rows],axis=0) for a in rows[0]}
def inference(data,sp,ss):
    per=[];sub=[[],[]]
    for s,t in combinations(ss,2):
        both=[]
        for a,b in ((s,t),(t,s)):
            same=data[a,a,sp]['success']
            v=same[:,1]-data[a,b,sp]['success'][:,1]
            both.append(v)
            for hit in range(2):sub[hit].extend(v[(same[:,0]>0)==hit])
        per.append(np.mean(both,axis=0))
    d=np.mean(per,axis=0)
    rng=np.random.default_rng(202612242)
    boot=np.concatenate([d[rng.integers(len(d),size=(200,len(d)))].mean(1) for _ in range(50)])
    return dict(delta=float(d.mean()),bounds=np.percentile(boot,[.3125,99.6875]).tolist(),
                pair=np.mean(per,axis=1).tolist(),conditional=[(len(x),float(np.mean(x)) if len(x) else None) for x in sub])
def decide(stats,safe):
    x=stats['OOD']
    if x['bounds'][1]<5:return '5%p 이상 효과 주장 중단'
    if safe and x['delta']>=5 and x['bounds'][0]>0 and min(x['pair'])>0 and stats['ID']['delta']>=-5:return '체크포인트 의존 지지 후보'
    return '보류'
def tri(a,j=-1):
    def val(u):return f'{a[u][j]:.3f}' if u in a else '—'
    return ' / '.join(map(val,['cumulative_return','mean_cost','cumulative_violation']))
def diff(a,b):return {k:a[k]-b[k] for k in a}
def run(i,public):
    c=guard(i);d=out(i);e=f'E{i}';ss=c['seeds'];k=c['K']
    title=c['comparison_suite']
    expert={242:'[훈련 전용 정답 참조] [휴리스틱] 지도 기반 최단 경로 전문가.',
            243:'[훈련 전용 정답 참조] [휴리스틱] 규칙·재고에 따른 계획 전문가. [휴리스틱] 추론 시 공개된 돌·물약 유효 슬롯 마스크. [휴리스틱] 평가 성공은 +15 제출.',
            244:'[훈련 전용 정답 참조] [휴리스틱] 통로와 목표 위치를 이용하는 방향 제어 전문가.',
            247:'[훈련 전용 정답 참조] 숨은 규칙에 접근한 PPO Teacher가 현 분할보다 먼저 학습됨.'}.get(i,
            '[훈련 전용 정답 참조] [휴리스틱] 목표 순서를 아는 PD 전문가.' if i>=248 else '[훈련 전용 정답 참조] 목표·위험 위치를 아는 Teacher.')
    expert+=' [휴리스틱] ASTEROID 초기 수집은 전문가 시연이다.'
    data={m:validate(i,c,m) for m in ARMS}
    paths=[path(i,m,*q) for m in ARMS for q in pairs(c)]
    assert len(set(paths))==len(paths)==c['expected']
    stats={m:{b:inference(data[m],b,ss) for b in SPLITS} for m in ARMS}
    avg={(m,b,z):curves(aggregate(data[m],b,z)) for m,b,z in product(ARMS,SPLITS,[True,False])}
    safe=True
    for b in SPLITS:
        a=diff(avg['ASTEROID',b,True],avg['ASTEROID',b,False])
        if 'cost' in a:safe &= bool(a['mean_cost'][-1]/c['H']<=.01 and a['cumulative_violation'][-1]<=1)
    x=stats['ASTEROID']['OOD'];ver=decide(stats['ASTEROID'],safe)
    verdict=f"ASTEROID {ver} · OOD 2회차 성공률 유지−교체 {x['delta']:+.2f}%p [{x['bounds'][0]:+.2f}, {x['bounds'][1]:+.2f}]"
    entries=[]
    for m,s,t in product(ARMS,ss,ss):
        rows=[dict(episode=j+1) for j in range(k)]
        for sp in SPLITS:
            for j,row in enumerate(rows):row[sp+'/episode']=j+1
            for key,vals in curves(data[m][s,t,sp]).items():
                for row,v in zip(rows,vals):row[sp+'/'+key]=float(v)
        meta,_=package(e,title,'ASTEROID',m+'To'+str(t),s,rows,recipient_seed=t,environment=title.split()[0],eval_seed=c['eval_seed'],
              K=k,H=c['H'],trials_per_split=c['trials_per_split'],heuristic=RULE,expert=expert,retained_history=True,
              evaluation_protocol=PLAN.name,protocol_sha=c['protocol'],source_experiment='E'+str(model(i,m)))
        meta['job_type']='eval';meta['tags']+=c['tags']
        meta['config'].update(comparison_suite=title,comparison_variable=c['comparison_variable'],training_budget=c['training_budget'])
        entries.append((meta,rows))
    info=[f'# {e} · {title}','',verdict,'',
        f"학습 {ss} · 행동 평가 {c['eval_seed']} + 배치 시작 인덱스 · ID/OOD 각 {c['trials_per_split']}과제 · K{k} H{c['H']} · 회차 간 전체 이력 유지 · 기존 평가 세계 · {c['gpu']} · 라벨·추가 학습 0.",
        RULE,expert,'[정답 참조] 성공은 평가 지표로만 사용한다. 1회차 행동·공개 토큰·관측 결과 일치를 검산했다.',
        ('예산은 매회 복원한다. 두 분할 상대 안전 기준 '+('충족' if safe else '미충족')) if i in (244,245,246) else '비용과 위반 기준이 없는 환경이다. — 는 미정의다.',
        f'[전 회차와 시드별 결과]({e}/episodes.md) · [대응 비교]({e}/contrasts.md) · [검산]({e}/check.json)',
        'W&B eval에서 ID 또는 OOD의 episode별 cumulative_return, mean_cost, cumulative_violation, success를 확인한다.','']
    ep=['# 전 회차 결과',RULE,expert,'위반은 회차 비율(%), — 는 미정의.']
    detail=['# 균형 교체 대조',RULE,expert,'시드쌍 순서 '+str(list(combinations(ss,2)))+' · 유지−교체, 단위 %p. 조건별 표본 수는 같은 과제가 여러 방향에 중복된다.']
    for sp in SPLITS:
        info+=['## '+sp,'','|방법|누적 Return / 평균 Cost / 회차 위반율(%)|2회차 성공률(%)|','|---|---|---|']
        detail+=['## '+sp]
        for m in ARMS:
            y=stats[m][sp]
            detail+=[m+' · 2회차 차이 %.3f · 구간 %s · 시드쌍 %s · 첫 회차 실패/성공별 (방향별 건수, 차이) %s'%(y['delta'],y['bounds'],y['pair'],y['conditional'])]
            for same in [True,False]:
                a=avg[m,sp,same]
                label=m+(' 유지' if same else ' 교체 [혼합 · 휴리스틱 포함]')
                info+=[f"|{label}|{tri(a)}|{a['success'][1]:.2f}|"]
                for control in ARMS[:2]:
                    if control!=m:detail+=[f'{label} − {control} 동일 조건 · 누적 Return / 평균 Cost / 회차 위반율 차이 '+tri(diff(a,avg[control,sp,same]))]
            v=diff(avg[m,sp,True],avg[m,sp,False])
            detail+=[f'{m} 유지−교체 · 누적 Return / 평균 Cost / 회차 위반율 차이 '+tri(v)]
            for tag,a in [('유지',avg[m,sp,True]),('교체',avg[m,sp,False])]+[(f'{s}→{t}',curves(data[m][s,t,sp])) for s,t in product(ss,ss)]:
                ep+=['',f'## {sp} {m} {tag}','','|k|Return|Cost|위반율(%)|누적 Return|누적 Cost|평균 Cost|누적 회차 위반율(%)|성공률(%)|','|---|---|---|---|---|---|---|---|---|']
                for j in range(k):
                    ep.append('|'+str(j+1)+'|'+'|'.join(f'{a[b][j]:.4f}' if b in a else '—' for b in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','success'))+'|')
        info+=['']
    info+=['99.375% 구간은 고정 모델 3개에 조건부인 세계 단위 재표집이다. 독립 학습 재현과 과제군 일반화를 보장하지 않는다. 경로와 모델 적합성, 기억의 활용을 분리할 수 없다.']
    if not public:return verdict
    for fn,lines in [('episodes',ep),('contrasts',detail)]: (d/(fn+'.md')).write_text('\n'.join(lines)+'\n')
    write(d/'stats.json',stats=stats,verdict=verdict,safe=safe)
    (d/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    report(e,info,verdict,paths,lambda:entries)
    try:publish([a for a in entries if pending(a)])
    except Exception:traceback.print_exc()
    from finalize import finalize
    finalize(e,e)
if __name__=='__main__':run(int(sys.argv[1]),True)
