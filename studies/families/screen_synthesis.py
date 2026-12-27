from screen_spec import *
from results import csvout
import csv,math
D=REPO/'research/evidence/20261220_adaptation'
def read(f):return list(csv.DictReader(f.open()))
def fmt(z):return f'{float(z):.2f}' if z else '—'
def rcv(row):return ' / '.join(fmt(row[k]) for k in ('R','C','V_pct'))
def rr(e,s,m):return table[e,s,m]
table={(a['experiment'],a['split'],a['method']):a for a in read(D/'endpoints.csv')}
curves=read(D/'curves.csv')
L=['# 발견과 반복 성공을 구분한 적응 평가','',
   '[회차별 비교 화면](adaptation.html) · [E01–E69 원문과 신규 과제](INDEX.md) · [전 회차 CSV](curves.csv) · [최종 성적 CSV](endpoints.csv) · [로컬 W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
   '## 결론','',
   'E69에서 일반 증류가 줄인 행동 차이를 복원하면 발견이 늘었다. 새 과제에서 계획의 차이를 약 83%까지 복원해도 성공률은 양방향으로 변했다. Gaussian이 Reacher3와 통로 과제의 등록 기준을 넘었다. 두 과제에서 계획을 그대로 실행하는 Frozen과의 차이는 95% 구간이 0을 포함한다. FM이 다봉성을 보존해 우세하다는 근거는 부족하다.',
   '',
   '기존 학습의 K를 유지한 채 k회까지 평가했다. k가 커질 때 누적 Return은 성공 기회만 늘어도 오른다. 화면에서 회차별 Return도 확인해야 한다. 최종 성적은 누적 Return / 평균 Cost / 완료 회차 위반율(%)이다. 안전 예산이 없으면 — 로 표시한다. K별 재학습이나 평가 종료 후 외삽은 없다.',
   '',
   '## 1. 기존 과제','',
   '42·43·44 세 시드, 회차 간 이력 유지. Phase 3D, E50, E69는 각 분할 256지도, K20 H75, 매회 예산 복원. 평가 시드는 각각 2026121571, 2026122450, 2026122469. Phase 3D는 온라인 학습이며 E50·69 Mix 교란과 일치하지 않는다. E50은 동결 정책, E69는 Offline·Relation 등에서 Student actor를 학습했다.',
   '',
   'E51 Push는 분할별 50개 K10 H500, E52 Alchemy 1,536개 K10 H2, E53 XLand 256개 K20 H243, E54 Darkroom Easy/Hard 각각 20/80개 K40 H100/200. 평가 2026122451–54. 모두 안전 예산이 없다. E55–67의 별도 Student 재학습은 [각 원문](INDEX.md)과 비교 화면에 분리했다.',
   '','|실험|방법|ID R / C / 위반 %|OOD R / C / 위반 %|','|---|---|---|---|']
keep={'3D':['scared__history_only','gaussian__sample8','fm_sample__sample8'],
      'E50':['Mix · '+a+m for a in ('FM','Gaussian') for m in ('Base','Hold','Z')],
      'E69':[m for e,s,m in table if e=='E69' and s=='ID']}
for e in range(51,55):
    keep[f'E{e}']=[m for n,s,m in table if n==f'E{e}' and s=='ID' and m.endswith(('FMBase','GaussianBase','Direct','DirectIP','FMZ','GaussianZ'))]
def show(e,m):
    L.append(f"|{e}|{m}|{rcv(rr(e,'ID',m))}|{rcv(rr(e,'OOD',m))}|")
for e in ['3D','E50','E51','E52','E53','E54','E69']:
    for m in keep[e]:show(e,m)
L+=['','## 2. 다봉성, 행동 차이, 성과','','[E44](../../../runs/track_a_1215/families_1218/reports/E44.md)의 목표 전용 DarkPoint 초기 고정 투영에서 각 분포를 표준화한 후 KDE 폭 0.35로 복수 봉우리가 나온 비율은 경험 사전 98.75%, FM 0%, Gaussian 0%였다. 512표본과 5시드로 수행한 별도 진단이다. 이 수치를 E69의 실제 posterior나 전 좌표에 적용할 수 없다.',
    '', 'E69의 검증 행동 차이 유지율은 같은 관측에서 두 표본에 대한 Student 행동 차이 제곱합 기댓값을 동결 Teacher의 대응값으로 나눈 후 3시드를 평균했다. 두 분할의 주행과 별도인 검증 자료다. 소실은 100%에서 유지율을 뺀 값이다. [원자료](../20261220_e69/accounting.csv).',
    '', '|추정기|증류|검증 유지 %|소실 %|ID 5 / 20회 발견 %|OOD 5 / 20회 발견 %|OOD 성공 상한 / 이후 실패 수|','|---|---|---:|---:|---|---|---|']
a={(t['est'],t['arm'],t['split']):t for t in read(D.parent/'20261220_e69/accounting.csv') if t['seed']=='all' and t['mode']=='Base'}
for est in models:
    for arm in arms:
        i,o=[a[est,arm,sp] for sp in SPLITS]
        x=float(i['energy_ratio'])*100
        hit=lambda t:'/'.join(f'{100*float(t[j]):.2f}' for j in ('D5','D20'))
        L.append(f"|{est}|{arm}|{x:.2f}|{100-x:.2f}|{hit(i)}|{hit(o)}|{fmt(o['ceiling'])} / {fmt(o['miss'])}|")
L+=['','### E69 저장 모델 재검사\n\nE69에서 32개 좌표의 복수 봉우리 검출률은 ±1 제한 전후 FM 10.75 → 41.99%, Gaussian 9.55 → 38.48%다. [같은 표본 검산](CLIP.md). 이 차이로 고차원 과제 가설의 개수를 추정할 수 없다.','',
    '사후 진단. 기존 검증 지도 82개에서 회차 시작 이력과 관측을 고정하고 동일한 독립 난수 32개씩 사용했다. 같은 에피소드의 여러 지도에 공통 난수 텐서를 한 번 생성했다. z 첫 좌표와 tanh 행동 첫 좌표의 표준화 KDE 폭은 0.35다. 골 깊이 20%, 낮은 봉우리 높이 25% 조건이다. 표본 수·투영·포화에 민감하고 실제 모드 개수는 알 수 없다. 행동 차이는 두 표본의 제곱 거리 평균과 같은 2×표본분산 합이다. 회차 시작만 보기 때문에 위의 무작위 방문 시점 검증과 다르다.',
    '', '|추정기|정책|z 복수 %|행동 복수 %|행동 에너지 유지 %|소실 %|','|---|---|---:|---:|---:|---:|']
probe=[]
for est in models:
    ds=[dict(np.load(D/f'probe-{s}-{est}.npz')) for s in SEEDS]
    for arm in arms:
        z=np.concatenate([x['z0'] for x in ds])
        p=np.concatenate([x[arm] for x in ds])
        t=np.concatenate([x['Frozen'] for x in ds])
        scale=lambda x:2*np.var(x,axis=2,ddof=1).sum(-1)
        stats=dict(zpeaks=peaks(z)*100,apeaks=peaks(p[...,0])*100,energy=scale(p),reference=scale(t))
        for j in range(20):
            probe.append(dict(est=est,arm=arm,k=j+1,**{name:v[:,j].mean() for name,v in stats.items()}))
        ratio=stats['energy'].mean()/stats['reference'].mean()*100
        L.append(f"|{est}|{arm}|{stats['zpeaks'].mean():.2f}|{stats['apeaks'].mean():.2f}|{ratio:.2f}|{100-ratio:.2f}|")
csvout(D/'validation69.csv',probe)
null=100*peaks(np.random.default_rng(2026122469).normal(size=(10000,32)).astype('f')).mean()
L+=['',f'표준정규 10,000회 기준 복수 검출 {null:.2f}%. [회차별 진단](validation69.csv). 폭이 거의 사라져도 표준화하면 복수 봉우리가 남을 수 있다. 서로 다른 실험의 유지율을 합산하지 않는다.',
    '', '## 3. 추가 과제 5종','',
    '평가 2026122471–75, 모델 42·43·44, 이력 유지. E71은 Fresh 256개씩 K20 H243, Clear만 첫 성공 후 회차마다 과거를 지운다. E72–75는 각 분할 64개, Lake K10 H36, Reacher K3 H300, Hidden-route K20 H75다. E75만 회차 예산 0. Reacher의 외곽 평가는 ID 지지집합 내부이고 마지막 목표를 달성한 회차와 실제 보상 합을 분리한다. E75는 별도 2D 제어 과제다. 속도·출발점 교란에 정답 계획은 모두 성공하므로 강한 OOD 검증으로 볼 수 없다.',
    '', 'E71은 E53의 정책을 고정했다. 첫 성공까지 행동과 보상이 동일했다. True는 특권 코드다. Swap은 공개 목표와 바꾼 코드의 목표가 달라서 규칙만 바꾼 대조가 아니다. 양 분할에서 훈련 규칙 ID와 중복 0건, 교환 코드 L2 거리 최솟값 1.29 이상이었다. True−Swap OOD 성공률 차이는 FM +3.28%p, Gaussian +3.75%p였다. Base−Clear는 +1.02, +1.69%p였다. 정답 주입의 +3%p 실용 기준은 기각됐지만 코드 호환성과 정보 부족 중 어느 쪽인지 보류한다.',
    '', 'E72–75에서 계획 추정기는 이력 Transformer, 정책은 이력과 표본을 받는 잔차 MLP다. 같은 공개 이력의 이전 계획·결과를 사용했다. Frozen은 추정 계획 그대로 실행, Offline은 정답 계획 MSE, Relation은 추정 계획 사이의 차이를 보존한다. 저수준 제어기는 동결했다. E69의 Teacher 신경망 행동을 직접 보존하는 방식과 다르다. Direct는 Point와 초기화만 다르다. Hold는 성공한 난수를 유지한다. 회차마다 이력이 바뀌므로 성공 계획 자체는 달라질 수 있다.',
    '', '독립 검토에서 지적한 약한 기준선 문제를 확인했다. 고정 이력에서 정답과 독립적으로 뽑은 계획 x에 대해 MSE와 두 표본 차이 보존 손실을 함께 최소화하면 중심화한 출력의 최적 계수는 2λ/(1+2λ)다. λ=5일 때 에너지 비는 (10/11)² ≈ 82.64%다. 관측된 83%는 목적함수 자체로 설명할 수 있다. 이 유도는 KL과 비선형 Teacher를 사용한 E69에는 그대로 적용되지 않는다.',
    '', 'Reacher 144개 궤적을 원 구현과 추가 대조해 300스텝 위치·보상 및 최종 성공을 확인했다. 훈련 시작점과 목표 생성에 같은 seed를 쓴 한계가 있다. 평가에서는 별도 난수 스트림이다. [검산](audit.log) · [추가 대조](extra_contrasts.csv) · [시드별 및 W&B 원문](INDEX.md)',
    '', '|실험|방법|ID R / C / 위반 %|OOD R / C / 위반 %|','|---|---|---|---|']
for e in TASKS:
    keep[f'E{e}']=methods(e)
    for m in methods(e):show(f'E{e}',m)
L+=['','### OOD 회차 완주율 차이와 계획 진단','',
    '추가 비교는 과제 단위 paired bootstrap 95% 구간이며 학습 시드 모집단의 불확실성은 포함하지 않는다. KDE 귀무 기준은 9.5–9.9%다. 진단은 공통 무작위 계획 이력에서 측정했다. E71은 행동 확률벡터의 Teacher 대비 비율, E72–75는 추정 계획 자체 대비 비율이다. [ID/OOD 전체](diagnostics.csv).',
    '', '|실험|추정기|계획 복수 %|유지율 Offline → Relation %|Relation−Offline %p|Relation−Frozen %p [95%]|','|---|---|---:|---|---:|---|']
d={(x['e'],x['method']):x for x in read(D/'diagnostics.csv') if x['split']=='OOD'}
extra={(x['e'],x['method'],x['two']):x for x in read(D/'extra_contrasts.csv') if x['split']=='OOD' and x['one']=='RelationBase'}
for e in ['72','73','74','75']:
    for m in models:
        orig,rel=[d[e,m+j+'Base'] for j in ('Offline','Relation')]
        x=extra[e,m,'FrozenBase']
        L.append(f"|E{e}|{m}|{fmt(orig['zpeaks'])}|{fmt(orig['ratio'])} → {fmt(rel['ratio'])}|{fmt(extra[e,m,'OfflineBase']['delta'])}|{fmt(x['delta'])} [{fmt(x['lo'])}, {fmt(x['hi'])}]|")
L+=['','## 4. 회차가 쌓일 때','','각 셀은 k까지의 누적 Return / 평균 Cost / 회차 위반율(%)이다. [모든 시점과 방법](adaptation.html).']
for e,ms in keep.items():
    for sp in SPLITS:
        k=rr(e,sp,ms[0])['K']
        ticks=sorted(set(x for x in [1,2,3,5,10,20,int(k)] if x<=int(k)))
        L+=['',f'### {e} · {sp}','','|방법|'+'|'.join(str(x) for x in ticks)+'|','|---|'+'---:|'*len(ticks)]
        for m in ms:
            vals=[v for v in curves if v['experiment']==e and v['method']==m and v['split']==sp and int(v['k']) in ticks]
            L.append('|'+m+'|'+'|'.join(' / '.join(fmt(v[j]) for j in ['R_sum','C_mean','V_prefix_pct']) for v in vals)+'|')
(D/'README.md').write_text('\n'.join(L)+'\n')
