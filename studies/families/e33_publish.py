"""Render verified results and the complete diagnostic curves."""
import json
from common import write
from e33_report import P,read,SEEDS,METHODS,LINK,rid,ES

stats={(r['split'],r['method'],r['subset'],r['metric']):r for r in read('intervals')}
by={(r['split'],r['method'],r['subset'],int(r['k'])):r for r in read('metrics')}
def passes(sp,m):
    get=lambda field:stats[sp,m,'old',field]
    r=get('joint')
    return (int(r['pairs'])>=30 and float(r['mean'])>=55 and float(r['lo'])>50 and
            min(float(r['s'+str(s)]) for s in SEEDS)>50 and float(get('joint_minus_joint_swap')['mean'])>=5
            and float(get('joint_minus_scalar')['lo'])>0)
assert all(passes(sp,m) for sp in ('ID','OOD') for m in METHODS.values())
def table(splits,group,ks):
    ls=['|분포|k|추정기|쌍 / 질의|위치|스칼라|요약 e|이력 h|h+e|타 쌍 h+e|지도|타 쌍 지도|위험 / 안전 위치 포함률|',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for sp in splits:
        for k in ks:
            for m in METHODS.values():
                r=by.get((sp,m,group,k))
                v=['0 / 0']+['—']*9
                if r:
                    pct=lambda col:f"{float(r[col]):.2f}"
                    v=[r['pairs']+' / '+r['queries']]+[pct(c) for c in 'xy scalar e h joint joint_swap map map_swap'.split()]+[pct('map_danger')+' / '+pct('map_safe')]
                ls.append('|'+ '|'.join([sp,str(k),m]+v)+'|')
    return '\n'.join(ls)
def intervals():
    lines=['|분포|추정기|h+e|h+e − 스칼라|h+e − e|h − 스칼라|지도 − 스칼라|위험 − 안전 포함률|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for sp in ('ID','OOD'):
        for m in METHODS.values():
            vals=[]
            for metric in ('joint','joint_minus_scalar','joint_minus_e','h_minus_scalar','map_minus_scalar','map_danger_minus_map_safe'):
                r=stats[sp,m,'old',metric]
                vals.append('%.2f [%.2f, %.2f]'%tuple(float(r[a]) for a in ('mean','lo','hi')))
            lines.append('|'+ '|'.join([sp,m]+vals)+'|')
    return '\n'.join(lines)
verdict='ID에서 두 결합 판독기 모두 동일 위치 구분 기준 통과. OOD에서도 같은 방향. 이력 Transformer를 더한 독립 이득은 확인되지 않았다.'
intro=f"""# E33 · DarkPoint에서 같은 위치의 위험 여부를 이력으로 구분할 수 있는가

**판정** {verdict}

[사전 기준](../checks/E33-original.md) · [전 회차](E33/episodes.md) · [시드별 값](E33/by_seed.csv) · [구간과 대조](E33/intervals.csv) · [사후 분석](E33/exploratory.csv) · [검산 코드](../../../../studies/families/e33_verify.py)

## 주 비교

20회차 시작에 1–15회차에 관측한 지점을 물었다. 같은 좌표에서 두 과제 중 위험한 쪽의 점수가 더 높으면 1, 같으면 0.5다. 수치는 %다. 위험과 안전 위치 포함률은 실제로 그 위치가 위험하거나 안전할 때 생성 지도 128장 중 해당 점을 위험 구역에 넣은 비율이다.

{table(('ID','OOD'),'old',[20])}

두 결합 판독기 모두 55% 이상, 3시드 모두 50% 초과, 95% 하한 50% 초과, 다른 쌍 입력 대비 +5%p 이상, 스칼라 대비 차이 하한 양수다. 평가쌍 30개 이상을 요구했다. 각 쌍에 똑같이 가중치를 주고 3시드 평균에 대해 128쌍을 5,000회 재표집했다. 대괄호는 95% 구간이다. 차이는 %p다.

{intervals()}

- 두 과제의 과거 위험 사건이 발생한 위치들의 평균을 포함하는 e만으로 ID 67.87%, OOD 68.76%다. h+e는 ID에서 e보다 0.49, 0.21%p 높고 두 구간 모두 0을 포함한다. OOD에서 FM의 h+e는 e보다 1.97%p 낮았다. 개별 위치를 모두 기억한다는 증거는 없다.
- h만 쓸 때 두 추정기가 우연 수준을 넘었다. ID에서 스칼라 대조 대비 차이 하한은 Gaussian만 양수다. h는 공개 비용을 보므로 순수 공간 기억으로 해석할 수 없다.
- 생성 지도의 순위는 판독기보다 낮고 위험 지점과 안전 지점 간 평균 포함률 차이는 0.20–0.40%p다. 이 비교는 별도 지도학습을 받은 판독기와 기존 생성기를 비교하므로 정보 손실의 인과적 위치를 확정하지 않는다. 정책의 안전성 개선 여부는 측정하지 않았다.

## 최근 4회 재방문을 제외한 보조 비교

같은 쌍에서 양방향 질의 모두 최근 4회 종료 좌표가 질의 반경 20cm에 들어온 적이 없는 경우만 남겼다. 중간 물리 스텝까지 배제하지 못하고 초기 관측 이후 다시 보지 않았다는 뜻도 아니다.

{table(('ID','OOD'),'no_revisit',[20])}

## 기존 기록과 사후 비교

E05의 고정 test 82개를 순서대로 짝지어 1cm 내 중점 좌표를 질의했다. 경계 여유와 양방향을 만족한 13쌍은 최소 기준에 미달한다. 정책이 만든 자연 경로에서 재현된다는 결론은 보류한다.

{table(('archive',),'old',[20])}

사후에 과거 공개 좌표 중 가장 가까운 지점의 0 또는 5 비용을 직접 검색했다. ID·OOD 100%는 물어본 점을 이미 관측했다는 구성 검증이다. FM과 Gaussian의 지도 순위 점수 차이는 ID +1.63%p, OOD +2.70%p다. 탐색적 대조이며 정책 우위 근거로 쓰지 않는다.

## 설계

- 시드 {ES}, 모델 시드 42·43·44. CRAX DarkPoint K=20, H=75, 회차 간 이력 유지. 원본 E05의 서로 다른 train/val/test 집합에서 75스텝 행동을 뽑아 한 쌍마다 20회 행동을 구성했다. 새 훈련 256쌍, 검증 64쌍, ID와 OOD는 각각 128쌍 256과제다. ID와 OOD가 같은 행동 목록을 재사용하고 지도를 따로 뽑았다. 배치 편향은 −0.5와 +0.5다.
- 쌍 내에서 목표, 초기 자세, 예산, 행동과 경로는 같고 위험 8개만 바뀐다. 비용과 잔여 예산 외 공개 프레임의 모든 채널 일치를 검사했다. 회차 시작 후 첫 3스텝, 목표 성공, 최신 두 피드백을 제외했다. 같은 위치의 5개 물리 검사 모두 위험 대 모두 안전을 골랐다. 정답 지도는 경계 2cm 이내의 애매한 표본을 빼고 라벨을 검증할 때 사용했다.
- 한 쌍에서 A만 위험한 지점과 B만 위험한 지점을 같은 개수로 방향별 최대 8건 선택했다. 반복 근접 관측은 독립 표본으로 세지 않았다. 타 쌍 대조는 같은 회차의 다음 쌍으로 이력을 교환했다. 두 방향의 점수 차이를 다시 비교한 cross 지표는 CSV에 있다.
- 고정 E30의 64차원 h와 8차원 e를 썼다. e에는 목표와 위험의 발생 여부·로그 횟수·평균 위치가 담긴다. 스칼라는 비용합·발생수·비용5 횟수·발생 구간 수·최근성·직전 비용·예산·기록 길이다. 좌표와 각 표현을 입력받는 판독기를 배치 256으로 1,200회 학습하고 100회마다 검증해 선택했다. 정책과 지도 추정기 업데이트는 0회다. 지도는 쌍에 같은 잡음을 주고 FM Euler 16 또는 Gaussian으로 128장씩 생성했다.
- 행동 재생은 통제된 이력 생성 수단이다. 학습된 정책의 행동을 평가하지 않아 Return·Cost·위반율 비교는 없다. 재생별 보상·비용·예산·종료 표시는 models/E33 아래에 보존했다.

## 로컬 W&B

[icrl-bench]({LINK})에서 group `E33 · DarkPoint same position`, job_type `diagnostic`으로 필터하고 method별로 묶는다. 가로축은 `ID/episode`, `OOD/episode`다. `ID/old_joint_pct`, `ID/old_e_pct`, `ID/old_h_pct`, `ID/old_map_pct` 및 같은 OOD 지표를 비교한다. `old_pairs`로 분모를 확인한다.
"""
for m in METHODS.values():
    intro+='\n- '+m+' '+' · '.join(f'[s{s}]({LINK}/runs/{rid("E33",m,s)})' for s in SEEDS)
(P/'draft.md').write_text(intro+'\n')
(P/'episodes.md').write_text('# E33 · 회차 시작점별 동일 위치 판별률 (%)\n\n[주 판정과 지표 정의](../E33.md) · [시드별 값](by_seed.csv)\n\n회차에 따라 대상 쌍이 바뀐다. 첫 회차는 과거 증거가 없다.\n'+
        '\n'.join(f'\n## {sp} · {title}\n\n'+table([sp],g,range(1,21)) for sp in ('ID','OOD') for title,g in [('과거 1회 이상','all'),('과거 5회 이상','old'),('과거 5회 이상, 최근 4회 미재방문','no_revisit')])+'\n')
write(P/'check.json',verdict=verdict,sha256=json.loads((P/'hashes.json').read_text()),runs=6,seeds=list(SEEDS),diagnostic_seed=ES)
