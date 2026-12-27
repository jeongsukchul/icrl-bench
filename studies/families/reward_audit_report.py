"""Write a separate descriptive appendix. The registered E123 report is unchanged."""
from pathlib import Path
import json
import numpy as np
from reward_transfer import TASK, SEEDS, HEADS, SPLITS, out

D=out(123)/'audit'
read=lambda name:json.loads((D/name).read_text())
def mean(rows,key):
    return np.mean([x[key] for x in rows])
def values(xs):
    return '|'.join(f'{x:.4f}' for x in xs)

rows=read('split.json')
grad=read('grad.json')
assert len(grad)==48
t=['# E123 사후 분석 · HiddenRoute에서 보상이 반영되는 과정','',
   '[기존 판정](../../E123.md) 유지. 2026-12-20, 시드 42·43·44. 새 정책 학습·주행·모델 선택 없음. 첫 표는 기존 2026123001 평가 원자료, 나머지는 동결 가중치와 학습용 입력을 이용한 내부 진단이다. 과제 내에서만 비교한다.','',
   'HiddenRoute에서 목표 y 추정에 보상을 반영한 FM과 달리 Gaussian은 통로 분류는 잘하면서도 y 예측은 거의 바꾸지 않았다. 통로 변수의 기울기가 상대적으로 큰 현상과 맞는다. DarkPoint는 반대로 Gaussian의 목표 기울기가 크며, FM도 성공 전이를 읽지만 좌표 추정과 분산 축소가 덜 된다. 이 차이는 최적화 가설을 지지한다. 다봉성이 필요한지 검증하려면 통로에 맞는 분류 손실과 목표 y 회귀를 함께 쓰는 비교군이 필요하다.','',
   '## 실제 평가에서 성공 보상을 지웠을 때','',
   '첫 성공 회차 종료 직후 32개 추정값의 평균과 정답 간 MAE, 표본 SD, 평균의 이동량이다. 왼쪽은 관측, 오른쪽은 가림. 이력별 표본으로 계산한 뒤 이력 출처와 시드 셀을 균등 평균했다. 표본 평균은 진단용이다. HiddenRoute는 DPT 43 성공 이력 부재로 5셀, 나머지는 6셀이다. 위치·종료는 남아 있고 가림은 분포 밖일 수 있다.','',
   '|분할|과제|방법|평균 MAE|가림 MAE|SD|가림 SD|평균 이동|원래 표본 MSE|가림 표본 MSE|',
   '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
for sp in SPLITS:
    for task in TASK.values():
        for head in HEADS[:3]:
            a=[r for r in rows if r['split']==sp and r['task']==task and r['head']==head and r['k']==1]
            r,m=[[x for x in a if x['condition']==c] for c in ['original','masked']]
            assert len(r)==len(m)==(5 if task=='HiddenRoute' else 6)
            v=[mean(x,k) for k in ['mu_mae','sd'] for x in (r,m)]+[mean(m,'mean_move'),mean(r,'mse'),mean(m,'mse')]
            t.append(f'|{sp}|{task}|{head}|{values(v)}|')
t+=['','## 첫 성공 전이에 할당된 attention과 예측값','',
    '원 학습 데이터를 만든 규칙으로 CPU에서 재구성한 입력이다. HiddenRoute의 세 시드 모두 원기록과 총 전이 수는 일치하나 전체 배열의 바이트 해시는 불일치한다. DarkPoint는 저장된 frames에서 직접 읽었다. 학습 입력 분포의 진단이며 실제 평가 attention 수치로 간주하지 않는다. 마지막 전이가 최초 성공이면 학습 시 후속 이력이 없어 제외했다.','',
    '시점은 최초 성공 전이 직후다. 각 이력에서 4개 slot × 2개 head가 성공 전이에 준 가중치의 최댓값 및 평균을 구한 뒤 이력 평균을 냈다. 최고 가중치는 상향 편향될 수 있다. 통로는 32개 표본별 argmax 정확도다. 보상만 0으로 바꾼 조건을 함께 표시한다.','',
    '|과제|시드|방법|조건|이력 수|최대|평균|목표 표본 MAE|통로 정확도|',
    '|---|---|---|---|---:|---:|---:|---:|---:|']
for e in (81,80):
    for s in SEEDS:
        for a in read(f'read_{e}_{s}.json'):
            acc=f"{a['gate_acc']:.4f}" if e==81 else '—'
            t.append(f"|{a['task']}|{s}|{a['head']}|{a['cond']}|{a['n']}|{values([a['peak'],a['mean'],a['mae']])}|{acc}|")
t+=['','## HiddenRoute Gaussian의 출력별 학습 상태','',
    '위와 같은 최초 성공 후 학습 이력에서 계산한 값이다. 통로는 3개 좌표의 평균이고 y는 1개 좌표다. log σ 하한은 −4다. NLL에서 상수항은 생략했다.','',
    '|업데이트|대상|평균의 MAE|예측 σ|하한 비율|NLL|',
    '|---|---|---:|---:|---:|---:|']
for k in (500,1000,1500,2000):
    for part in ['gate','y']:
        a=[r for r in read('nll.json') if r['step']==k and r['part']==part]
        t.append(f'|{k}|{part}|'+values([mean(a,u) for u in ['mu_mae','sd','floor','nll']])+'|')
t+=['','## 공유 인코더에서의 손실별 기울기 비율','',
    '학습 데이터에서 시드별 16개 배치 × 64개를 원래의 균등 이력·시점 추출 방식으로 새로 뽑아 고정했다. 성공 조건 없이 계산했다. 각 체크포인트에서 비목표 손실과 목표 손실의 기울기 L2 norm 비율을 배치별로 구한 뒤 중앙값을 표시한다. HiddenRoute는 통로 3차원 / y 1차원, DarkPoint는 위험 좌표 16차원 / 목표 2차원이다. 두 손실의 합을 실제 모델 손실과 대조했다. 공통부는 token encoder, 첫 Read와 slot이다. Gaussian NLL과 FM 속도 MSE 각각 안에서의 비율이다.','',
    '실제 학습 시점에 저장한 gradient나 AdamW 적용 후 업데이트 크기가 아니다. 두 신호의 크기 차이가 간섭의 원인인지, 이미 학습한 해의 결과인지는 분리할 수 없다. 첫 Read의 가중치와 함께 해석하되, 다봉성이나 인과 효과를 입증하지 않는다.','',
    '|과제|방법|업데이트|시드 42|시드 43|시드 44|',
    '|---|---|---|---:|---:|---:|']
for task in ('HiddenRoute','DarkPoint'):
    for m in ('Gaussian','FM'):
        for k in (500,1000,1500,2000):
            g=sorted([r for r in grad if r['task']==task and r['method']==m and r['step']==k],key=lambda x:x['seed'])
            assert [r['seed'] for r in g]==list(SEEDS)
            t.append(f'|{task}|{m}|{k}|'+values([x['ratio'] for x in g])+'|')
t+=['','[시드·출처별 오차](split.json) · [NLL](nll.json) · [기울기](grad.json) · [독립 검토](independent.md)','',
    '독립 검토 의견 중 이동 배율은 학습 정답에서 제외됨을 확인했다. Alchemy는 결과 코드 7과 최고점 15가 일치해 보상 가림 뒤에도 성공 단서가 남는다. HiddenRoute에서 평균이 사전분포로 완전히 돌아간다고 단정할 수 없다.']
(D/'report.md').write_text('\n'.join(t)+'\n')
