"""Publish all paired diagnostics. Run after independent geometric checks."""
import json
from common import write,ROOT
from e34_report import P,read,ES,SEEDS,MODELS,LINK,rid,NAMES,SPLITS
c={(a['model'],a['subset'],a['effect'],a['split'],a['metric']):a for a in read('contrasts')}
r={(a['model'],a['subset'],a['arm'],a['split'],int(a['k'])):a for a in read('metrics')}

def rule(tag,kind,effect):
    def get(sp,m):return c[tag,kind,effect,sp,m]
    a,b=[get(sp,'accuracy') for sp in SPLITS]
    if min(int(a['pairs']),int(b['pairs']))<30:return '표본 부족'
    if float(a['hi'])<3:return '등록 크기 기각'
    if (float(a['mean'])>=3 and float(a['lo'])>0 and float(b['mean'])>0
            and all(float(get(sp,'brier')['mean'])<=0 for sp in SPLITS)):return '재현 후보'
    return '보류'
def effect_table(kind):
    lines=['|생성기|주효과|ID 순위 차이 %p [95% 구간]|OOD 순위 차이 %p [95% 구간]|ID / OOD Brier 변화|판정|',
           '|---|---|---:|---:|---:|---|']
    for tag in MODELS:
        for effect,title in [('Alignment','정렬'),('Storage','기억')]:
            a,b=[c[tag,kind,effect,sp,'accuracy'] for sp in SPLITS]
            delta=' / '.join(f"{float(c[tag,kind,effect,sp,'brier']['mean']):+.4f}" for sp in SPLITS)
            def cell(x):return '%+.2f [%+.2f, %+.2f]'%tuple(float(x[k]) for k in ('mean','lo','hi'))
            lines.append('|'+ '|'.join([tag,title,cell(a),cell(b),delta,rule(tag,kind,effect)])+'|')
    return '\n'.join(lines)
def table(splits,kind,ks):
    lines=['|분포|k|방법|쌍 / 질의|구분 %|Brier ↓|위험점 포함 %|안전점 포함 %|동률 %|목표 오차 m ↓|검증 원 손실 ↓|',
           '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for sp in splits:
        for k in ks:
            for tag in MODELS:
                for arm in NAMES:
                    a=r.get((tag,kind,arm,sp,k))
                    cols=['0 / 0']+['—']*7
                    if a:
                        cols=[a['pairs']+' / '+a['queries']]+[f"{float(a[key]):.{n}f}" for key,n in zip(
                         ('accuracy','brier','risk','safe','ties','goal_m','val_original'),(2,4,2,2,2,3,4))]
                    lines.append('|'+ '|'.join([sp,str(k),tag+arm]+cols)+'|')
    return '\n'.join(lines)
for tag in MODELS:
    assert rule(tag,'old','Alignment')=='재현 후보' and rule(tag,'old','Storage')=='보류'
    assert rule(tag,'future','Alignment')!='재현 후보' and rule(tag,'future','Storage')!='재현 후보'
verdict='이미 관측한 위치에서 Gaussian·FM 모두 정렬 주효과는 재현 후보, 개별 기억 주효과는 보류. 30cm 밖 신규 위치는 Gaussian 두 주효과 보류, FM 두 주효과의 +3%p 기각.'
text=f"""# E34 · 관측 위치에 대한 정렬 손실과 개별 위험 위치 기억

**등록 판정** {verdict}

[사전 기준](../checks/E34-original.md) · [1~20회차](E34/episodes.md) · [각 시드](E34/by_seed.csv) · [대조 및 구간](E34/contrasts.csv) · [재검산 코드](../../../../studies/families/e34_verify.py)

## 1. 과거 관측 지점

20회차 시작에 1–15회차의 같은 위치에서 어느 과제가 위험했는지 구분한다. 두 과제는 같은 목표·예산·초기 자세·행동·경로를 공유하고 위험 8개가 다르다. 각 방향에서 최대 8개씩 같은 수로 선택했다. 5개 물리 검사 모두 위험한 쪽과 모두 안전한 쪽만 사용했다.

{effect_table('old')}

{table(SPLITS,'old',[20])}

- 기본형도 추가 학습했다. 두 개입을 함께 썼을 때 기본형 대비 Gaussian은 ID +5.59%p, OOD +7.81%p, FM은 ID +5.12%p, OOD +4.26%p였다. 이 단순 차이가 두 개입의 시너지를 뜻하지는 않는다.
- ID에서 Memory와 Centroid의 차이는 Gaussian +1.13%p [−1.17, 3.43], FM +0.72%p [−1.34, 2.71]다. 메모리를 다른 과제와 바꿔 넣으면 순위가 반전되므로 입력에 의존하나, 개별 위치 전체가 평균 한 점보다 유리하다고 확정할 수 없다.
- GBoth의 OOD 구분은 68.44%였다. 위험 위치를 위험하다고 표시한 지도 비율은 12.25%, 안전 위치를 위험하다고 표시한 비율은 9.68%였다. 68.44%는 위험 지점 탐지율이 아니다.

## 2. 신규 위치

6회차 시작 시점의 같은 모델에 미래 정보는 제공하지 않았다. 이후의 실제 공통 경로 중 당시 모든 공개 종료좌표와 출발점에서 30cm를 초과해 떨어진 점을 평가에만 사용했다. ID 107쌍 1,010건, OOD 110쌍 1,148건이다. 이 거리 조건만으로 서로 다른 위험 원판이라는 보장은 없다.

{effect_table('future')}

{table(SPLITS,'future',[6])}

정렬의 신규 지점 Brier 오차는 두 생성기, 두 분포 모두 증가했다. 기존에 관측한 지점의 구분 개선이 먼 위치의 위험 예측 개선으로 이어졌다는 근거가 없다. OOD 20회차 목표 오차는 GBase 0.302m에서 GBoth 0.352m, FBase 0.330m에서 FBoth 0.375m가 됐다. 후속 정책 실험의 사전 기준에 미달한다.

### 거리 기준을 10cm 초과로 완화한 보조 결과

{table(SPLITS,'near',[6])}

## 3. 조건과 측정법

- CRAX DarkPoint. E33 재사용, 배치·행동 시드 2026122433, 평가 표본 및 미래 지점 선정 시드 2026122434, 모델 42·43·44. K=20, H=75, 회차 초기화 후 과거 이력 유지. 기존 행동 재생의 훈련 256쌍, 검증 64쌍, ID와 OOD 각각 128쌍 256과제. 정책을 평가하지 않은 지도 진단이다.
- G는 Gaussian, F는 FM이다. 두 생성기 모두 E30의 64차원 이력 Transformer와 원래 8차원 공개 요약, 정규화, 정책을 고정했다. 목표와 위험 중심 8개의 18차원 지도 생성부만 배치 64로 600회 학습했다. 학습 조건과 시드별로 총 38,400개의 이력 시작점 표본을 학습에 제시하며 중복을 허용했다. 최종 가중치를 사용했다. 검증 원 손실은 같은 검증 1,024개 표본의 Gaussian NLL 또는 FM 속도 MSE로 생성기 안에서 비교한다.
- Base는 원 손실만 사용했다. Align은 과거 피드백에서 위험/안전 각 8개를 복원추출해 이용 가능한 클래스에 같은 가중치를 줬다. 8개 생성 지도에서 가장 가까운 위험 중심까지의 거리 d에 sigmoid((0.20−d)/0.04)를 적용해 평균한 확률로 이진 교차엔트로피를 계산했다. 계수는 0.5다. FM 표본은 Euler 16으로 생성했다.
- Memory는 과거 비용 5인 지점의 좌표 목록을 보존했다. 생성기는 11×11 격자의 각 점에서 개별 위치까지의 최대 RBF 반응(표준편차 15cm)을 받았다. 위치 목록이 비면 0이다. 안전 좌표는 메모리에 저장하지 않았다. Both는 정렬과 기억을 함께 적용했다. Centroid는 모든 위험 좌표의 평균 한 점으로 같은 RBF를 계산했다. Frozen은 추가 학습 전 E30, Swap은 Memory의 추론 때 상대편 메모리만 교체했다. 양쪽 이력과 메모리의 모순도 Swap의 결과에 영향을 줄 수 있다.
- 각 이력에서 공통 잡음으로 지도 128장을 생성했다. 질의 위치가 위험 중심에서 20cm 안에 있는 표본의 비율을 점수로 썼다. 위험 쪽이 높으면 1, 같으면 0.5, 낮으면 0이다. Brier는 ((1−위험 쪽 점수)²+안전 쪽 점수²)/2다. 양쪽을 균형 표집했으므로 자연 발생 위험률의 보정 평가와 다르다. 목표 오차는 해당 분포 전체 과제의 지도 표본 평균 목표와 실제 목표의 거리다.
- 쌍 안에서 질의를 평균하고 각 쌍과 모델 시드에 같은 가중치를 줬다. 95% 구간은 시드 평균 후 과제 쌍을 5,000번 재표집했다. 정렬 주효과는 ((Align−Base)+(Both−Memory))/2, 기억 주효과는 ((Memory−Base)+(Both−Align))/2다. 각각 ID +3%p 이상, 하한 양수, OOD 양수, 양 분포 Brier 비악화, 각각 30쌍 이상이 후보 조건이다. ID 상한이 3%p보다 작으면 그 효과 크기를 기각한다. 재사용한 평가 과제의 탐색적 판단이다.

## 4. 로컬 W&B

[icrl-bench]({LINK})에서 group `E34 · DarkPoint observed alignment`와 job_type `diagnostic`을 선택한다. 생성기별로 나눈 다음 arm별로 묶는다. X축은 `ID/episode` 또는 `OOD/episode`, Y축은 `old_accuracy`, `future_accuracy`, `old_brier`, `future_brier`에 같은 분포 접두사를 붙인다. 학습 곡선 X축은 `train/updates`, Y축은 `train/alignment`와 `val/original`이다. Frozen과 Swap에는 별도 학습이 없다.
"""
for tag in MODELS:
    for arm in NAMES:
        name=tag+arm
        text+='\n- '+name+' '+' · '.join(f'[s{s}]({LINK}/runs/{rid("E34",name,s)})' for s in SEEDS)
(P/'draft.md').write_text(text+'\n')
(P/'episodes.md').write_text('# E34 · 회차 시작 기준 위험 위치 구분\n\n[주 결과 및 정의](../E34.md) · [시드별 수치](by_seed.csv)\n\n대시는 조건을 만족하는 질의가 없는 회차다. 회차마다 대상 쌍과 질의가 달라진다.\n'+
    '\n'.join(f'\n## {sp} · {title}\n\n'+table([sp],g,range(1,21)) for sp in SPLITS for title,g in
             [('all','1회 이상 과거'),('old','5회 이상 과거'),('future','미래 경로 30cm 초과'),('near','미래 경로 10cm 초과')])+'\n')
write(P/'check.json',verdict=verdict,sha256=json.loads((P/'hashes.json').read_text()),runs=42,seeds=list(SEEDS),diagnostic_seed=ES)
