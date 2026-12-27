"""Append-only analysis companion to the registered ML1 Push report."""
import csv
from common import *
D=ROOT/'reports/E28'
with (D/'audit.csv').open() as f:rows=list(csv.DictReader(f))
ls=['# ML1 Push · 목표 추정과 적응 진단','',
    '[등록 결과](../E28.md) · [분할·시드·회차별 원자료](audit.csv) · [추정 검산 코드](../../../../../studies/families/mw_audit.py) · [Fable의 첫 검토](../../checks/E28-review.md)','',
    '등록 판정은 후속 검증 권고다. 아래는 결과를 본 뒤 수행한 원인 점검이다. 평가 시드 2026122428, ID와 추가 OOD 각 50개 과제. 세 학습 시드 42–44에 같은 과제를 배정하고 중앙·Oracle은 결정론적 한 세트를 공통 사용했다. K=10, H=500. 매회 같은 과제로 재시작하고 앞선 회차의 공개 이력을 유지했다. Cost와 예산이 없어 위반율도 정의되지 않는다.','',
    '성공은 500스텝 중 한 번이라도 도달한 경우다. 마지막 보상 10은 마지막 순간까지 보상 포화 범위에 있는지 보여주는 보조 지표다. 목표 오차는 예측한 XY와 과제의 목표 XY 거리다. 이력 제거 열은 저장한 정책을 동일한 난수에서 다시 계산한 좌표 오차다. 이력을 지운 조건으로 로봇을 재실행하지 않았으므로 해당 조건의 Return이나 성공률을 추정하지 않는다.','',
    '중앙과 Oracle의 예측 좌표는 이력에 무관하다. Gaussian 평균은 표본 모델의 평균 출력을 사용했다. 모든 표본과 평균의 제안 좌표를 다시 계산해 원자료와 0.000001m 이내에서 일치함을 확인했다. 외삽 조건의 |x|는 0.11–0.15m이고, 미학습 ID와 물체 출발 위치 및 목표 y가 같다.','']
for sp in SPLITS:
    ls.extend(['## '+sp,''])
    for method in ['center','oracle','mean','gaussian','fm']:
        ls.extend(['### '+method,'','|회차|Return|누적 Return|Cost|위반율|성공률|마지막 보상 10|목표 오차 cm|이력 제거 시 오차 cm|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for k in range(1,11):
            data=[r for r in rows if r['split']==sp and r['method']==method and int(r['episode'])==k]
            avg=lambda field:np.mean([float(d[field]) for d in data])
            ls.append(f"|{k}|{avg('return'):.2f}|{avg('cumulative_return'):.2f}|—|—|{avg('hit_pct'):.2f}%|{avg('last_reward_10_pct'):.2f}%|{avg('xy_cm'):.2f}|{avg('empty_xy_cm'):.2f}|")
        ls.append('')
(D/'audit.md').write_text('\n'.join(ls)+'\n')
