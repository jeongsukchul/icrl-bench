"""Summarize observational diagnostics without modifying E89 verdicts or evaluation arrays."""
import pandas as pd
import numpy as np
from common import ROOT
D=ROOT/'reports/cross_task_audit'
p=pd.read_csv(D/'push_phase.csv')
x=pd.concat([pd.read_csv(D/f'push_replay{s}_full.csv') for s in [42,43,44]])
assert len(x)==150 and not x.duplicated(['seed','task']).any()
assert set(x.split)=={'OOD'} and set(x.method)=={'ASTEROID'}
x['xy']=x.near_steps>0
x['height']=x.push_ready_steps>0
x['error']=abs(x.R-x.archived)
for s,g in x.groupby('seed'):
    ref=np.load(ROOT/f'raw/E89-{s}-ASTEROIDFull-OOD.npz')
    np.testing.assert_allclose(g.archived,ref['reward'][:,0])
    x.loc[x.seed==s,'same_success']=g.success.to_numpy()==ref['success'][:,0]
l=['# Push의 ASTEROID Full · 기존 정책 사후 진단','',
   '[원 평가](../E89.md) · [E91 대조](../E91.md) · [보관 이력별 행동](push_phase.csv) · [Fable 검토](../../checks/E113-brief.md)','',
   '학습 42·43·44, 평가 2026122461, ID/OOD 각 50과제, K=10 H=500, 회차 사이 공개 이력 유지. 비용과 예산 미정의. 전체 점수는 기존 GPU 평가값을 유지한다.','',
   '|시드|ID 누적 Return / 성공률|OOD 누적 Return / 성공률|OOD 완주 수/500|','|---|---:|---:|---:|']
for s in [42,43,44]:
    cells=[]
    for sp in ['ID','OOD']:
        f=np.load(ROOT/f'raw/E89-{s}-ASTEROIDFull-{sp}.npz')
        cells.append(f"{f['reward'].sum(1).mean():.1f} / {100*f['success'].mean():.2f}%")
    l.append(f"|{s}|{'|'.join(cells)}|{f['success'].sum()}|")
l+=['','## 첫 회차에서 손이 어디까지 갔나','',
   '저장된 GPU 평가와 같은 50개 OOD 초기 상태와 모델을 CPU로 첫 회차만 재생했다. 사전 8개 점검과 겹치므로 합산하지 않는다. Sawyer의 목표 지점은 퍽 중심에서 x 방향으로 −5 mm다. XY 오차 2 cm 이내이면 정렬, 동시에 높이 오차 4 cm 이내이면 밀기 자세로 세었다. 500스텝 전후 중 한 번 이상 도달한 궤적 수다. 실제 접촉 여부와는 다르다.','',
   '|시드|XY 정렬|밀기 자세|재생 성공|성공 판정 일치|Return 절대차 중앙값 / 최대|','|---|---:|---:|---:|---:|---:|']
for s,g in x.groupby('seed'):
    l.append(f'|[{s}](push_replay{s}_full.csv)|{g.xy.sum()}/50|{g.height.sum()}/50|{g.success.sum()}/50|{int(g.same_success.sum())}/50|{g.error.median():.5f} / {g.error.max():.2f}|')
l+=['',f'총 150회에서 XY 정렬 {x.xy.sum()}회, 밀기 자세 {x.height.sum()}회. 밀기 자세와 회차 성공이 동시에 기록된 경우는 {int((x.height & (x.success==1)).sum())}회다. 시드 44의 XY 정렬 스텝 중앙값은 {x[x.seed==44].near_steps.median():.1f}/500이다. 첫 자세 진입과 성공의 시간 순서는 이 집계에서 알 수 없다. CPU 재생의 수치 차이가 연속 제어 궤적에서 누적될 수 있다. 이 진단은 이후 9회의 실패 원인을 확정하지 않는다.','',
    '## 동일한 관측과 이력에서의 명령 오차','',
    'E61의 학습 제외 5개 과제, 10회 × 16시점, 시드당 800개 질의. 보관된 탐색 궤적에 DPT·ASTEROID를 적용했다. 전문가 행동 라벨을 Sawyer 구현과 비교했다. MSE는 네 행동 축 평균이다. 반대 방향 비율은 전문가 XY 명령의 크기가 0.1을 넘는 질의 중 두 벡터 내적이 음수인 비율이다.','',
    '|시드|모델|접근 MSE|하강 MSE|밀기 MSE|밀기에서 상하 명령 / 전문가|밀기 XY 반대 방향|','|---|---|---:|---:|---:|---:|---:|']
for (s,m),g in p[p.model.isin(['DPT','ASTEROID'])].groupby(['seed','model']):
    g=g.set_index('phase')
    a=g.loc['push']
    l.append(f"|{s}|{m}|{g.loc['approach','mse']:.3f}|{g.loc['lower','mse']:.3f}|{a.mse:.3f}|{a.uz:+.3f} / {a.target_uz:+.3f}|{100*a.opposite_xy_rate:.1f}%|")
l+=['','같은 자료에서도 두 정책은 수집 분포가 다르다. DPT의 훈련 이력은 이 진단용 시연과 생성 방식이 같다. ASTEROID는 첫 단계 전문가 이력 이후 Student 이력을 사용한다. DPT가 해당 시연에서 정밀한 행동을 예측해도 스스로 밀기 자세를 만들 수 있다는 보장은 없다.','',
    '## 해석과 한계','',
    '공개 관측에는 손과 퍽 좌표가 들어 있다. Sawyer의 접근과 하강 규칙은 목표를 쓰지 않는다. 따라서 해당 단계의 오류를 숨은 목표 추정 실패만으로 설명하기 어렵다. 직접 이력 정책은 폭 32, 두 번의 cross-attention, 연속 tanh와 MSE를 사용한다. ASTEROID는 88만 전이를 실행했지만 단계별 마지막 회차 16만 개만 후보 라벨로 쓴다. 총 4천×64 샘플이다. 밀기 자세의 학습 라벨 비율은 저장되지 않았다.','',
    '어려운 자세가 학습 자료에서 부족하거나 이력에 과도하게 의존한다는 가설은 아직 검증되지 않았다. E91은 목표 코드 외에도 손·퍽 상대 좌표, 제어기 구조와 라벨을 함께 바꾸었다. 같은 제어기와 동일 데이터로 입력만 달리하는 검증 없이는 원인을 하나로 귀속할 수 없다.','',
    '재현 파일은 studies/families/push89_audit.py, push89_replay.py SEED --full, push89_report.py다.']
(D/'push.md').write_text('\n'.join(l)+'\n')
