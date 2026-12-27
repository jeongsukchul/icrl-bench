"""Crossed bootstrap for E162-163, rule (not repetition) is the task cluster."""
import sys,json
import numpy as np
from event_spec import *
from shape_publish import report

def table(names):
    return ['|'+names+'|','|'+'---|'*(1+names.count('|'))]
def row(*v):return '|'+ '|'.join(f'{x:.5f}' if isinstance(x,(float,np.floating)) else str(x) for x in v)+'|'
def pooled(data):
    mean=lambda names:np.mean([data[k] for k in names],axis=0)
    for rule in RULES:
        data[rule]=mean([label(m,n,rule) for m,n in product(SOURCES,NS)])
    for group,models in [('Prior',SOURCES[:2]),('Learned',SOURCES[2:])]:
        data[group]=mean([label(m,n,'SumNLL') for m,n in product(models,NS)])
    for n in NS:
        for r in RULES:data[r+str(n)]=mean([label(m,n,r) for m in SOURCES])
def compare(i,values):
    b=48 if i==162 else 256
    rng=np.random.default_rng(ES[i]+2000)
    sw=rng.multinomial(3,[1/3]*3,8000)/3
    mw=rng.multinomial(b,[1/b]*b,8000)/b
    w=(sw[:,:,None]*mw[:,None,:]).reshape(8000,-1)
    comparisons=[('SumNLL','MaxNLL'),('Learned','Prior'),('SumNLL','AllMax'),('MaxNLL','MinMax')]
    for n in NS:
        comparisons.append((f'SumNLL{n}',f'MaxNLL{n}'))
        for m in SOURCES:
            for r in ('MaxNLL','AllMax','MinMax'):
                comparisons.append((label(m,n,'SumNLL'),label(m,n,r)))
    for direct in DIRECT:
        comparisons.extend((k,direct) for k in (*RULES,*METHODS[:-2]))
    lines=table('분할|비교|Δ누적 Return|98.75% 구간|시드 42·43·44')
    decision=[]
    for sp,d in values.items():
        names=list(d)
        x=np.stack([d[m][:,:,-1,2] for m in names],-1)
        if i==162:x=x.reshape(3,32,b,-1).mean(1)
        dist=w@x.reshape(3*b,-1)
        for ix,(a,c) in enumerate(comparisons):
            j,k=names.index(a),names.index(c)
            seeds=(x[:,:,j]-x[:,:,k]).mean(1)
            avg=seeds.mean()
            lo,hi=np.quantile(dist[:,j]-dist[:,k],[.00625,.99375])
            lines.append(row(sp,a+' − '+c,avg,f'[{lo:+.5f}, {hi:+.5f}]',', '.join(f'{s:+.5f}' for s in seeds)))
            if ix<2 and sp=='OOD':
                margin=TASKS[ENV[i]][-1]
                verdict='지지 후보' if avg>=margin and lo>0 and min(seeds)>0 else '실용 우위 확대 중단' if hi<margin else '보류'
                decision.append(f'{"AB"[ix]} {a} − {c} {avg:+.4f} [{lo:+.4f}, {hi:+.4f}] · 양수 {sum(seeds>0)}/3 · {verdict}')
    return lines,decision
def build(i):
    guard(i)
    folder=out(i)
    env,b,k,h=TASKS[ENV[i]][:4]
    meta=f'평가 {ES[i]}, 학습 42·43·44. ID·OOD 각 {b}개. K={k}, H={2 if i==162 else h}. 회차 간 이력 유지. Cost·예산·위반율 해당 없음.'
    jobs=[]; files=[]; common={}; allvals={sp:{} for sp in SPLITS}
    for s in SEEDS:
        d=folder/f's{s}'
        entries=json.loads((d/'entries.json').read_text())
        assert len(entries)==43
        jobs.extend(entries)
        with np.load(d/'metrics.npz') as f:
            for sp in SPLITS:
                for key in ('world','order' if i==162 else 'keys'):
                    val=f[sp+key]
                    np.testing.assert_array_equal(common.setdefault(sp+key,val),val)
                if i==162:np.testing.assert_array_equal(f[sp+'world'],np.tile(np.arange(48),32))
                for m in METHODS:
                    path=raw(i,s,m,sp)
                    assert digest(path)==path.with_suffix('.sha').read_text()
                    files.append(path)
                    v=f[sp+m]
                    assert np.isfinite(v).all() and v.shape==(b,k,5)
                    np.testing.assert_allclose(v[...,2],v[...,0].cumsum(1))
                    allvals[sp].setdefault(m,[]).append(v)
    assert len(files)==252 and len(jobs)==129
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    by_method={(m['config']['seed'],m['config']['method']):r for m,r in jobs}
    cols='누적 Return|회차 성공 %|한 번 이상 성공 %'
    tab=table('분할|방법|'+cols)
    seeds=table('분할|방법|시드|'+cols)
    episodes=table('분할|방법|시드|k|회차 Return|회차 성공 %|'+cols)
    diagnostics=table('분할|방법|평균 고유 후보|MaxNLL·SumNLL 불일치 %|MinMax 동률 %|MaxNLL 동률 %|SumNLL 동률 %|학습 코드 거리|선택 코드 전이당 NLL'+('|정답 포함 %|양립 후보 존재 %|양립 선택 %|양립 규칙 수' if i==162 else ''))
    summary=table('분할|방법|'+cols)
    def avg(sp,m,key):
        return np.mean([r[sp+'/'+key] for s in SEEDS for r in by_method[s,m][1:]])
    for sp,v in allvals.items():
        for m in list(v):v[m]=np.stack(v[m])
        pooled(v)
        for m,arr in v.items():
            x=arr.mean(1)
            tab.append(row(sp,m,*x.mean(0)[-1,2:]))
            if m in (*RULES,'Prior','Learned',*DIRECT):
                summary.append(tab[-1])
            for s,a in zip((*SEEDS,'평균'),[*x,x.mean(0)]):
                seeds.append(row(sp,m,s,*a[-1,2:]))
                episodes.extend(row(sp,m,s,t+1,*r) for t,r in enumerate(a))
            if m in METHODS and m not in DIRECT:
                values=[avg(sp,m,'unique')]+[100*avg(sp,m,j) for j in ('max_sum_change','minmax_tie','maxnll_tie','sumnll_tie')]
                values.extend(avg(sp,m,j) for j in ('ref_distance','nll_per_event'))
                if i==162:
                    values.extend(100*avg(sp,m,j) for j in ('true_in_pool','consistent_in_pool','consistent_choice'))
                    values.append(avg(sp,m,'consistent_rules'))
                diagnostics.append(row(sp,m,*values))
    diffs,decision=compare(i,allvals)
    val=table('시드|검증 NLL|섞은 코드 NLL|양성 %')
    gaps=[]
    for s in SEEDS:
        a=by_method[s,'EventFit'][-1]
        gaps.append(a['valid/shuffled_nll']-a['valid/nll'])
        val.append(row(s,a['valid/nll'],a['valid/shuffled_nll'],100*a['valid/hit_rate']))
    disagree=np.mean([avg('OOD',label(m,n,'AllMax'),'max_sum_change') for m,n in product(SOURCES,NS)])
    gate=f'보류 이력에서 정답 코드 NLL이 더 낮은 시드 {sum(x>0 for x in gaps)}/3. OOD AllMax 2~{k}회차 동일 후보에서 MaxNLL과 SumNLL 선택 코드 불일치 {100*disagree:.3f}%. '+('기전 해석 최소 조건 통과.' if min(gaps)>0 and disagree>=.05 else '기전 미식별. 성능 판정은 유지한다.')
    spec=('48개 규칙마다 32개 순서, OOD는 축별 묶음. 회차당 물약 선택과 제출 한 번. 결과와 보상은 범주 하나로 센다. 모든 제안을 최근접 signed permutation으로 투영했다. 정답 포함과 이력 양립은 사후 열거다.' if i==162 else
          '기존 ID·OOD 규칙에서 새 초기 배치로 평가했다. 각 전이의 성공 여부와, 실패한 조작에서 다음 시야가 있으면 변화 여부의 조건부 NLL을 더했다. 공개 목표와 학습 규칙의 조합은 실제 생성기와 다를 수 있다. 학습 제안은 연속 코드다. 고유 코드 수는 고정 투영값으로 근사했다.')
    desc=f'각 분포와 N에 동일 가중치. Prior는 Uniform·TrainPrior, Learned는 Gaussian·GMM4·FM의 SumNLL 평균이다. A·B OOD만 주 대조다. 실용 문턱 +{TASKS[ENV[i]][-1]}, 구간 하한 양수 및 3시드 양수면 지지 후보, 상한이 문턱 미만이면 확대 중단, 나머지는 보류다. 시드와 규칙을 대응 재표집한 8,000회 구간이다. 시드 3개로 일반화에 한계가 있다.'
    for name,rows in [('episodes',episodes),('seeds',seeds),('deltas',diffs),('diagnostics',diagnostics),('summary',tab)]:
        (folder/(name+'.md')).write_text('\n'.join([f'# E{i} · {env} · {name}','',meta,spec,desc,'',*rows])+'\n')
    links=' · '.join(f'[{title}](E{i}/{file}.md)' for file,title in [('episodes','전 회차'),('seeds','시드'),('deltas','대응 비교'),('diagnostics','후보 진단'),('summary','전체 평균')])
    lines=[f'# E{i} · {env} 관측 누적과 최대 단일 NLL','',*decision,'',meta,spec,desc,'',gate,'',links,'',*summary,'',
           '## 주요 차이','',*diffs[:8],*diffs[2+(len(diffs)-2)//2:8+(len(diffs)-2)//2],'',
           '## 사건 예측기 검증','',*val,'','검증 이력 48개, 전이당 평균. 양성은 Alchemy에서 +15, XLand에서 양의 보상이다. 동률과 불일치 등 후보 진단은 빈 이력을 제외한다. 규칙 분기 후 제어 이력은 달라질 수 있다.',
           'W&B에서 job_type=eval, config.method로 그룹화하고 ID/episode, OOD/episode에 cumulative_return, mean_success, discovered를 본다. EventFit은 train/updates와 train/nll이다.','',
           '## 전체 조건','',*tab]
    report(f'E{i}',lines,' · '.join(decision),files,lambda:jobs)
if __name__=='__main__':build(int(sys.argv[1]))
