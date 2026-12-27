from e44_view import r,d,rows,avg
from e44_stats import SPEED,CONT,D
from shape_publish import ROOT,report,package
import numpy as np,json,csv
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
tasks=['Corners','Alchemy','RoomZ','RoomRaw','Goal','Full','Raw','darkpoint','Car','XLand','Push','Nav',*SPEED]
def jobs44():
    for s in range(42,48):
        for m in ('Gaussian','FM','Exact','FMplus'):
            records=[]
            for i,t in enumerate(tasks):
                for x in rows:
                    if x['seed']!=s or x['method']!=m or x['task']!=t:continue
                    group=x['group']
                    if group not in ('Multi','TestAll','IDAll','OODAll','IDM2','IDM4','IDM8','TestT0','TestT1','TestT2','ID','OOD'):continue
                    rec=dict(task_index=i,group_index=['Multi','TestAll','IDAll','OODAll','IDM2','IDM4','IDM8','TestT0','TestT1','TestT2','ID','OOD'].index(group))
                    rec.update({k:v for k,v in x.items() if k not in ('task','method','group','seed')})
                    records.append(rec)
            if records:
                assert len(records)<100
                yield package('E44','Latent audit','Gaussian',m,s,records,task_labels=tasks,
                    group_labels=['Multi','TestAll','IDAll','OODAll','IDM2','IDM4','IDM8','TestT0','TestT1','TestT2','ID','OOD'],
                    eval_seed=2026122444,protocol='20261219_latent_audit',frozen=True)

def table(fields,values):
    return ['|'+'|'.join(fields)+'|','|---|'+'---:|'*(len(fields)-1)]+['|'+'|'.join(str(x) for x in row)+'|' for row in values]+['']
def dumpcsv():
    fields=list(dict.fromkeys(k for a in rows for k in a))
    with (r/'by_seed.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def build():
    extra=json.loads((r/'extra.json').read_text())
    pri=json.loads((r/'projection.json').read_text())['records']
    st=json.loads((r/'start.json').read_text())['rows']
    raw=sorted(D.glob('E44-*.npz'))
    assert len(raw)==99 and len(st)==15 and len(pri)==17 and len(list(jobs44()))==24
    for x in extra['Alchemy']:
        assert np.min(x['observed_exact_recovery'])==1 and x['mean_residual']<1.e-8
    def f(v):return f'{v:.4f}'
    def pct(v):return f'{100*v:.2f}%'
    def vals(t,g,m,names):
        return [f(avg(t,g,m,key)) for key in names.split()]
    lines=['# E44 · 같은 이력에서의 가설 복원과 행동 반응 · 과제별 판정','',
        '전체 과제에서 정답이 단봉이라는 설명은 지지되지 않는다. 네 방향 목표에서는 FM이 확률을 더 잘 복원했다. 일반 DarkPoint의 목표 전용 모델은 초기 분포의 한 투영에서 두 봉우리를 놓쳤다. 두 구역은 평균에서 소실된 세부 정보가 좌우 결정을 바꾸지 않았다. 실제 주행 개선과 일반적인 모드 붕괴는 미확정이다.',
        '', '동결 체크포인트를 재생한 오프라인 진단이다. 새 정책, 학습 전이, 실차 주행, 비용 및 위반율 측정이 없다. 개발 자료 재사용, 모델 시드 42–44, Goal은 42–46, Nav는 42–47이다. 진단 난수 기준 2026122444. 아래 값은 조건 내 평균 후 모델 시드 균등 평균이다. 과제 간 숫자를 합치지 않는다.',
        '', '## 1. 유한 가설을 평균에서 구분할 수 있는가','',
        '조건부 지지점이 여러 개인 경우에 한정했다. 알려진 후보 행렬 Z에 상수 열을 추가한 행렬의 랭크가 후보 수와 같으면 확률 전체를 평균에서 복원할 수 있다. 분리 가능한 표의 크기는 실제 비교한 후보 집합의 종류 수다. 속도 과제는 가능한 연속 구간 36개를 구성했다. Mean 오류는 각 방법의 표본 평균에서 가장 가까운 정확한 평균을 찾아 다른 분포를 고른 비율이다. 동률이면 첫 항목을 쓴다. 이 판독기는 정책에 제공되지 않는다.']
    finite=['Corners','Alchemy','RoomZ','RoomRaw',*SPEED]
    geo=[]
    for t in finite:
        a=d['geometry'][t+'_42']
        gs=[d['geometry'][t+'_'+str(s)] for s in (42,43,44)]
        geo.append([t,a['dim'],str(min(x['rank_min'] for x in gs))+'/'+str(a['k']),f"{a['unique']}/{a['groups']}",f(min(x['gap'] for x in gs))]+([pct(avg(t,'Multi',m,'mean_failure')) for m in ('Exact','FM','Gaussian')] if t!='swimmer' else ['—']*3))
    lines+=['']+table(['과제','차원','계수/후보','평균 종류/표','최소 L2 간격','참 표본 오류','FM 오류','G 오류'],geo)
    lines+=['통제 DarkPoint의 4개 코드는 지도마다 다르다. 3개 모델과 지도 320장씩에서 랭크 4를 재현했다. 32차원이라는 사실만으로 충분하지 않다. 참 표를 알고 있고 평균을 정확히 안다는 조건이다.',
      '', 'Alchemy는 공유 Teacher 한 개다. 48규칙에 임의 확률을 줄 때는 랭크 33이다. 2,425개 허용 균등 믿음은 모두 구별됐다. 시드 42–44의 기존 FM ppo200 이력(2026121665, ID·순서 OOD 각 32×48, K=10, H=2, 이력 유지)에서도 정확한 평균의 표 복원율은 100%였다. 사후에 만든 두 비균등 분포는 같은 평균에서 최적 행동이 0과 3으로 다르다. 단일 합성 반례이며 실제 허용 이력에 포함되지 않는다.',
      '', 'RoomZ에서 384개 고유 믿음 중 28개가 14쌍의 중복 평균을 만든다. 4번째 부호가 오른쪽 구역을 가리켜 P(우)=(1+E[z₄])/2이다. 이 과제의 양쪽 선택에 한해 같은 평균에서 최적 구역이 달라질 수 없다. 실제 actor가 이 공식을 쓴다는 증거는 없다. one-hot인 RoomRaw의 평균은 전체 확률이다.',
      '', '## 2. 정답에 맞는 가설을 뽑는가','',
      'TV는 모든 후보 중 최근접으로 배정한 확률의 총변동거리다. 0이 가장 좋다. 참 표본 TV는 유한 표본 오차의 기준이다. 불가 질량은 배제된 후보로 간 비율이고, 거리는 가장 가까운 유효 코드까지 좌표당 RMS다. 실제 코드와의 거리가 커도 TV가 작게 나올 수 있다. FM−참 TV가 0.05 이상이면 등록한 복원 오차 후보다.']
    sub=[(t,'Multi') for t in finite[:-1]]+[(t,g) for t in finite[:1]+finite[2:4] for g in ['ID','OOD']]
    lines+=['']+table(['과제','조건','참 TV','FM TV','G TV','FM 불가','G 불가','FM 거리','G 거리','오차 후보'],
       [[t,g,*[f(avg(t,g,m,'tv')) for m in ['Exact','FM','Gaussian']],*[pct(avg(t,g,m,'invalid')) for m in ('FM','Gaussian')],*[f(avg(t,g,m,'distance')) for m in ('FM','Gaussian')], '예' if avg(t,g,'FM','tv')-avg(t,g,'Exact','tv')>=.05 else '아니오'] for t,g in sub])
    lines+=['## 3. 같은 관측에서 코드만 교체하는 경우','',
      '연속 행동은 tanh(정책 평균)의 차원별 표준편차 RMS다. 이산 행동은 참 후보 두 개를 독립적으로 뽑았을 때 argmax가 서로 다를 확률이다. 평균 대조는 연속에서는 평균 코드를 입력한 행동과 후보별 행동 기댓값 사이 RMS, 이산에서는 평균 코드 선택과 개별 후보 선택 불일치 확률이다.']
    lines+=['']+table(['과제','참 후보 교체','평균 대조','FM 표본 반응','G 표본 반응'],
        [[t,*vals(t,'Multi','Exact','response mean_mismatch'),*([f(avg(t,'Multi',m,'pred_response')) for m in ['FM','Gaussian']] if t!='swimmer' else ['—','—'])] for t in finite])
    sets=[]
    for arm in ('exact','fm','gaussian'):
        q=[]
        for s in (42,43,44):
            with np.load(D/f'E44-Sets-{s}.npz') as a:q.append(a[arm][a['valid']].mean(0))
        sets.append([arm,*map(pct,np.mean(q,0))])
    lines+=['Alchemy 참 코드 반응은 각 코드를 16회 반복하고 돌 축 세 개에 평균한 진단이다. FM·G 반응은 첫 돌 축에 16개씩 서로 다른 토큰을 넣은 여덟 묶음에서 계산해 참 반복 조건과 직접 비교할 수 없다. 이 차이를 확인하기 위해 같은 첫 축에서 실제 집합 입력끼리도 비교했다. 아래는 검토 후 추가한 보조 대조다. 각 후보 수 내 다음 이력의 집합으로 바꾼 경우와 같은 이력에서 난수만 바꾼 경우를 구분했다.','']
    lines+=table(['16개 묶음','다른 믿음으로 교환','같은 믿음 재추출','평균 반복 대비'],sets)
    lines+=['## 4. 이력당 정답 하나인 자료와 연속 코드','',
       'Energy score는 E‖표본−정답‖−½E‖표본−독립 표본‖의 좌표 RMS 버전이다. 작을수록 좋다. 같은 공개 이력에서 시점 세 개씩 평가했다. 차이는 FM−Gaussian 시드별 범위다. swap은 다른 과제의 참 코드를 현재 관측에 넣은 반응이며 동일 이력과 양립하는 후보를 보장하지 않는다. XLand는 초기 argmax 변화율이다.']
    data=[]
    for t in CONT:
        for group in (['IDAll','OODAll'] if t=='Push' else ['TestAll']):
            ag='TestT0' if t=='XLand' else group
            diff={m:[x['energy'] for x in rows if x['task']==t and x['method']==m and x['group']==group] for m in ('FM','Gaussian')}
            a=np.subtract(diff['FM'],diff['Gaussian'])
            data.append([t,group,*[f(avg(t,group,m,'energy')) for m in ('FM','Gaussian')],f'{a.min():+.4f}…{a.max():+.4f}',*[f(avg(t,ag,m,'pred_response')) for m in ('FM','Gaussian')],f(avg(t,ag,'FM','swap')) if t!='Push' else '—'])
    lines+=['']+table(['과제','조건','FM 에너지','G 에너지','차이 범위','FM 행동','G 행동','swap'],data)
    lines+=['### 시작 시점의 추가 탐색','',
      '전체 지도 자료의 코드를 각 Teacher의 첫 주성분에 투영하고 표준화했다. PC1 방향은 추정기에 맞춰 바꾸지 않았다. 64개씩 경험 사전에서 재표집한 256묶음과 이력 16개별 표본을 같은 폭 0.35의 정규 커널로 비교했다. 최대 밀도 대비 prominence 10% 이상의 봉우리가 2개 이상인 묶음의 비율이다. SafeCar는 주변분포 비교로만 본다. 아카이브에는 훈련 자료도 포함된다.','']
    lines+=table(['대상','사전 재추출','FM','G','PC1 분산 비중','같은 평균 분포의 행동 차이'],
        [[t,*[pct(np.mean([v[key] for v in pri if v['task']==t])) for key in ['null','fm','gaussian','pc1_fraction']],f(np.mean([v['delta'] for v in pri if v['task']==t]))] for t in ['Goal','Full','Raw','darkpoint','Car']])
    lines+=['마지막 열은 초기 관측에서 actor 반응을 보고 같은 평균을 가진 두 합성 분포를 만들었을 때 평균 행동의 L2 차이다. 각 분포는 아카이브 코드의 서로 다른 비음수 가중치다. 실제 사후 간 격차를 뜻하지 않는다.',
      '', '목표 전용 Goal에 한해 512개 표본, 학습 시드 5개, 시드별 시작 관측 16개로 다시 계산했다. 첫 frame만 남겨 이후 이력을 제거했고 같은 난수 64개 재생 시 전체 시퀀스 첫 출력과 최대 오차 0.0005 미만임을 확인했다. 아래는 사후 민감도 검사다.','']
    lines+=table(['512개','폭 .20','폭 .35','폭 .50','표준편차','중앙 ±.25 질량'],
        [[m,*map(pct,np.mean([v['peaks'] for v in st if v['method']==m],0)),f(np.mean([v['spread'] for v in st if v['method']==m])),pct(np.mean([v['central'] for v in st if v['method']==m]))] for m in ['prior','fm','gaussian']])
    lines+=['초기 한 축에서 보인 차이다. 전체 32차원 분포의 모드 수, 학습 중 붕괴 여부, 뒤 회차의 모드 수는 확정할 수 없다.','',
      '## 5. 좌표 직접 추정 및 해석적 대조','']
    lines+=table(['2D 초기 방위','참 TV','FM TV','FM+ TV','G TV','FM 불가','FM+ 불가'],
        [[k,*[f(avg('Nav','IDM'+str(k),m,'tv')) for m in ('Exact','FM','FMplus','Gaussian')],*[pct(avg('Nav','IDM'+str(k),m,'invalid')) for m in ('FM','FMplus')]] for k in (2,4,8)])
    lines+=['Nav는 8개 방위 중 단서와 맞는 2/4/8방향이다. 극각을 가장 가까운 방위에 배정했다. 반경 이동과 무관한 첫 선택 전 분포다. 같은 좌표 표본을 정책 후보로 사용한다. 이력 이후의 2회 적중은 [E42](E42.md)의 별도 검사다. 방향을 구별하는 능력과 실제 목표 반경을 맞히는 능력은 다르다.',
     '', 'E23 Bandit에는 Teacher와 FM이 없다. 두 규칙은 왼쪽 성공 확률 기댓값 0.4+0.2p로 첫 규칙 확률 p를 알 수 있다. 독립 Beta 사후는 같은 평균인데도 횟수에 따라 분산이 다르다. E43의 스칼라 평균·분산은 홀짝을 잃는다. [E43 통제 결과](E43.md)에서 관측 오류 20%의 최적 적중은 50%, 모멘트만 보면 37.5%였다. 둘은 해석 대조로만 포함한다.',
     '', '## 사용 자료와 제한','',
     '- Corners는 평가 2026121791–95, ID·OOD 각 160개 지도, 목표 절댓값·위험 배치·15개 방향 집합 공개, 128표본. 첫 공개 관측으로 actor를 검사한다. 원래 K20 H75다. 지도별 마스크들은 독립이 아니다.',
     '- Alchemy는 2,425개 가능 믿음의 평균을 전수 검사하고, 후보 수당 최대 64개씩 469개에 1,024표본을 사용했다. 첫 축 집합 대조는 그중 다른 동일 크기 비교가 가능한 420개다. Room은 E41의 2026122441 신규 384이력과 순서 OOD 384이력, 각 8회 실패 후 이진 선택, 128표본이다. 두 과제 모두 FM 정책을 고정했다.',
     '- Goal은 목표 좌표만 남긴 DarkPoint Teacher, Full은 위험 8개까지 포함해 인코딩, Raw는 직접 좌표, darkpoint는 과거 CRAX의 전체 지도 Teacher다. Car도 목표만 인코딩한다. CRAX·일반 DarkPoint 각 보류 자료의 첫 16개에서 시작·유효 중간·마지막 frame, 원 이력을 유지했다. 64표본씩이다. 이는 보류 archive이며 ID/OOD 주행 성적이 아니다. SafeCar의 과거 주행 평가 보류를 해제하지 않는다.',
     '- 속도 과제는 훈련 제한값 8개 중 공개 속도와 이진 비용에 맞는 구간을 균등하게 두었다. 실제 값이 구간 안에 있음을 확인했다. 기존 K10 H200. Swimmer에는 대응 FM과 Gaussian archive가 없어 Teacher와 중립 입력만 확인했다. 추정 성적을 대신 채우지 않았다.',
     '- XLand는 규칙 64차원, 검증 256개씩, 원 K20 H243, 청크 위치 0·27·57, 64표본, 초기 행동만 복원. ML1 Push는 2026122428, ID·OOD 50과제씩, K10 H500, 0·5·9회 누적 이력, 각 64표본. 스크립트의 접촉 직후 고정 자세를 사용했다. 접근 단계에서는 목표에 따른 행동 변화가 없다.',
     '- Nav는 101–108 각 128세계, K40 H1, 첫 16개 후보. E44는 과제군별 보유한 기준 설정의 진단이며 과거의 모든 파생 모델을 다시 비교하지 않았다. 진행 중인 이력 전용 증류 Student 자체에는 교체할 z가 없다.',
     '', '## 자료와 W&B','',
     '[시드·시점·후보 수별 전체 CSV](E44/by_seed.csv) · [표현의 랭크 및 지도 재표집 구간](E44/metrics.json) · [추가 검산](E44/extra.json) · [투영](E44/projection.json) · [첫 시점 재생](E44/start.json) · [초기 분포 그림](E44/start.html) · [원자료](../raw/)',
     '', 'W&B에서 group_index=0은 후보 2개 이상, 1은 보류 전체다. config.task_labels와 config.group_labels를 참조한다. task_index별 tv, invalid, distance, energy, mean_failure, response, pred_response를 비교한다. Exact는 동일 개수 참 표본, response는 공통 참 후보 변화다. 보조 합성·주성분 분석은 위 로컬 자료에서 확인한다.']
    report('E44',lines,'과제별 판정 · 일괄 단봉성 설명 미지지',raw,jobs44)
if __name__=='__main__':build()
