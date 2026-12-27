"""Final paired evaluation. All inference uses maps crossed with training seeds."""
from itertools import combinations
import json
import numpy as np
from allmax_spec import (ID, EVAL, SEEDS, METHODS, SOURCES, SPLITS, ROOT, guard, out, read, digest)
from shape_publish import report
from matched_report import table, row


def contrast(delta):
    gen=np.random.default_rng(2026125156)
    sw=gen.multinomial(9,[1/9]*9,8000)/9
    mw=gen.multinomial(256,[1/256]*256,8000)/256
    sampled=np.stack([((mw@a.T)*sw).sum(1) for a in delta.transpose(2,0,1)],axis=1)
    lower,upper=np.quantile(sampled,[.00625,.99375],axis=0)
    seeds=delta.mean(1)
    return seeds.mean(0), lower, upper, seeds


def build():
    guard()
    d=out(ID)
    entries=[]; files=[]; data=[]
    for s in SEEDS:
        path=d/f's{s}'
        data.append(read(path/'metrics.npz'))
        entries.extend(json.loads((path/'entries.json').read_text()))
        for key,sha in json.loads((path/'hashes.json').read_text()).items():
            f=ROOT/'raw'/key
            assert digest(f)==sha
            files.append(f)
    assert len(set(files))==126 and len(entries)==63
    (d/'entries.json').write_text(json.dumps(entries,allow_nan=False))
    legend='분할|방법|누적 Return|누적 Cost|평균 Cost|회차 위반 %'
    prefix='k|회차 Return|회차 Cost|회차 위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %'
    absolute=table(legend)
    episodes=table('분할|방법|시드|'+prefix)
    curves=table('분할|방법|'+prefix)
    seeds=table('시드|'+legend)
    diag=table('분할|방법|5회 내 발견 %|20회 내 발견 %|발견 후 성공 %|한 축 이상 전부 탈락 %|통로 전부 탈락 %|목표 전부 탈락 %|선택 인덱스 다름 %|후보에 없는 조합 %|y 범위 이탈 %|통로 동점 %|서로 다른 통로 수|y 폭|채택 y 이탈 %')
    deltas=table('분할|대조|Δ누적 Return|구간|Δ누적 Cost|Δ평균 Cost|구간|Δ위반 %p|양수 시드|시드 순 ΔReturn')
    effects={}
    for sp in SPLITS:
        values={}
        for m in METHODS:
            a=np.stack([u[sp+m] for u in data])
            v=np.stack([u[sp+m+'diag'] for u in data])
            assert np.isfinite(a).all() and np.isfinite(v).all()
            values[m]=a[:,:,-1,3:]
            absolute.append(row(sp,m,*values[m].mean((0,1))))
            for idx,s in enumerate(SEEDS):
                seeds.append(row(s,sp,m,*values[m][idx].mean(0)))
                for k,z in enumerate(a[idx].mean(0),1):
                    episodes.append(row(sp,m,s,k,*z))
            for k,z in enumerate(a.mean((0,1)),1):
                curves.append(row(sp,m,k,*z))
            details=list(v.mean((0,1,2))[3:]*100) if m in SOURCES else ['—']*10
            if m in SOURCES:
                details[7:9]=v.mean((0,1,2))[10:12]
            diag.append(row(sp,m,100*v[:,:,4,0].mean(),100*v[:,:,-1,0].mean(),
                            100*v[...,2].sum()/v[...,1].sum(),*details))
        for a,b in combinations(METHODS,2):
            if a=='TrainPrior' and b in SOURCES:a,b=b,a
            diff,lo,hi,seed=contrast(values[a]-values[b])
            effects[sp,a,b]=diff,lo,hi,seed
            deltas.append(row(sp,a+' − '+b,diff[0],f'[{lo[0]:+.5f}, {hi[0]:+.5f}]',diff[1],diff[2],
                              f'[{lo[2]:+.5f}, {hi[2]:+.5f}]',diff[3],(seed[:,0]>0).sum(),
                              ', '.join(f'{z:+.4f}' for z in seed[:,0])))
    titles=[]; verdicts=[]
    for a in SOURCES:
        if a=='TrainPrior':continue
        diff,lo,hi,seed=effects['OOD',a,'TrainPrior']
        risk=[effects[sp,a,'TrainPrior'] for sp in SPLITS]
        safe=all(v[2][2]<=.01+1e-10 and v[2][3]<=1+1e-10 for v in risk)
        bad=any(v[0][2]>.01+1e-10 or v[0][3]>1+1e-10 for v in risk)
        ok=safe and lo[0]>0 and (seed[:,0]>0).all() and diff[0]>=.5
        decision='후보 유지' if ok else '확대 중단' if hi[0]<=0 or bad else '보류'
        verdicts.append(a+' '+decision)
        titles.append(f"{a} − TrainPrior OOD ΔReturn {diff[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}], Δ평균 Cost {diff[2]:+.4f}, Δ위반 {diff[3]:+.3f}%p. 양수 {(seed[:,0]>0).sum()}/9. {decision}.")
    intro=[f'학습 시드 42~50, 신규 평가 {EVAL}, ID·OOD 각각 256개 공통 지도. K20 H75, 회차 간 이력 유지, 매회 예산 0. 보상과 비용은 각각 이진이다. 모든 방법에 예산 위반이 남는다.',
           'AllMax는 매회 32개 중 통로와 목표 y를 축별로 채택한다. 최대 오차 0.5 이하인 첫 후보를 쓰며 전부 탈락하면 최소 오차 후보를 쓴다. Uniform은 환경의 실제 균등 사전, TrainPrior는 336개 학습 코드의 경험분포, 세 학습기는 E137 Free 이력 조건부 표본이다. DPTFull·ASTEROIDFull은 행동 직접 출력 참조다.',
           '4개 주 비교는 TrainPrior 대비 OOD 누적 Return이다. 동일 지도·학습 시드를 대응시킨 교차 재표집 8000회, 양측 98.75% 구간이다. 나머지 차이는 기술 통계다.']
    expl='발견 뒤 성공은 첫 성공 다음 회차부터 회차 수로 가중한다. 전부 탈락·인덱스·조합 비율은 전체 회차 기준이다. 이탈은 |y|>0.75, 동점은 학습기 clip 후 통로 최대값 동점이다. 사전분포는 정수 통로를 직접 뽑는다. 직접 정책에는 후보 진단을 적용하지 않는다.'
    for name,tab in [('episodes',episodes),('curves',curves),('seeds',seeds),('deltas',deltas),('diagnostics',diag)]:
        (d/(name+'.md')).write_text('\n'.join(['# E156 · HiddenRoute AllMax','',*intro,expl,'',*tab])+'\n')
    lines=['# E156 · HiddenRoute AllMax 후보 분포','',' · '.join(verdicts),'',*titles,'',*intro,
           '[회차 평균](E156/curves.md) · [전 회차](E156/episodes.md) · [시드](E156/seeds.md) · [진단](E156/diagnostics.md) · [짝지은 차이](E156/deltas.md)',
           '',*absolute,'',expl,'',*diag,'',*deltas]
    report('E156',lines,' · '.join(verdicts),files,lambda:entries)


if __name__=='__main__':build()
