"""Verified local report and existing per-chat delivery ledger."""
import csv,sys,fcntl
from datetime import datetime
from zoneinfo import ZoneInfo
from paths import ROOT, D, I, SEEDS,ES,sha,read
from record import CFG,jobs
import notify_chat as chat

def stamp():
    return datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')

def fmt(v):
    if v=='NA':return '—'
    try:return f'{float(v):.5f}'
    except ValueError:return v

def render(e):
    env,k,h,n,var,base=CFG[e]
    folder=ROOT/'reports'/e
    source=read(folder/'verified.json')
    assert all(sha(ROOT/'raw'/f)==value for f,value in source['files'].items())
    def rows(filename):
        with (folder/filename).open(newline='') as file:
            return list(csv.DictReader(file))
    curves,contrasts,checks=map(rows,('curves.csv','contrasts.csv','checks.csv'))
    ready=chat.load(ROOT/'ready.json')
    when=ready.get(e,{}).get('completed') or stamp()
    verdict=' · '.join(k+' '+v for k,v in source['verdict'].items())
    link='http://127.0.0.1:8080/sukchul/icrl-bench'
    total=len(SEEDS[e])*2*(2 if e=='E10' else 1)
    lines=[f'# {e} · {env}', '',f'**검산 완료 {when}** · 등록 판정 **{verdict}** · {total}/{total}개 분할·시드·모형','',
           f'[등록 원본](../../../../research/protocols/20261218_latent.md) · [실행 전 보완](../../../../research/protocols/20261218_latent_addendum.md) · [모든 시드·회차]({e}/curves.csv) · [짝지은 차이]({e}/contrasts.csv) · [점검]({e}/checks.csv) · [원자료](../raw/)',
           '',f'학습 시드 {list(SEEDS[e])}, 평가 {ES[e]}, 시드별 ID·OOD 각 {n}과제, K={k}, H={h}. 에피소드 사이 이력 유지. 추가 학습 0회.','']
    if e=='E09':
        lines+=['저장된 E07 이력을 다시 쓴 사후 분석이다. 4개 출처에 같은 가중치를 주고, 회차 16~20의 첫 관측에서 원래 잡음 한 표본을 복원했다. 목표만 인코딩한 동결 PPO-Lag Teacher의 정답 코드 대비 tanh 평균 행동 MSE를 계산했다. 새 주행이 없어 Return과 Cost, 위반율은 해당하지 않는다.',
          '', 'original은 실제 잔차, rotate는 4회 좌표쌍 평면 회전, sign은 허용 좌표 부호 교란이다. 잔차 길이와 경계 좌표를 유지했다. 각 8개 변형 중 실제 변형된 항만 비교한다. donor는 다른 과제의 잔차를 이식할 수 있는 일부 경우에 한정한다. 채택률과 조건부 차이는 점검표를 참조한다. 기각률은 회전 불가 쌍 또는 부호 변경 불가 좌표의 비율이다. 변위 보정 열은 원본 대비 행동 변화량을 코드 변위 제곱으로 나눈 값이다.',
          '', '주 대조는 OOD에서 실제 FM 잔차와 회전·부호 대조 각각의 차이다. 양수면 원래 방향의 행동 오차가 더 크다. 임의 방향이 Teacher가 생성 가능한 코드라는 보장은 없으며, 배포 시 정답 코드로 오차 방향을 바꿀 수 있다는 의미도 없다.']
    if e=='E17':
        lines+=['48규칙 × 32회 반복. OOD에서는 같은 규칙의 축 제시 순서를 묶어서 바꿨다. 비용과 위반율은 미정의다. 6회차의 색 선택만 Axis Gaussian에서 Axis FM으로 전환한 뒤 Gaussian으로 복귀한다. 두 분기를 같은 난수로 평가하고 전환 확률로 가중했다. 뒤에 25가 붙은 방식은 배치 순위 상위 25%로 경계 동점에 같은 확률을 줬다.',
          '', 'stay는 유지, always는 모두 전환, random은 전체 무작위, disagree는 서로 다른 제안을 우선하는 무작위다. reward는 즉시 기대보상, info는 관측 엔트로피, future는 최적 후속 가치, qstar는 즉시 보상과 최적 후속 가치의 합, qpi는 Gaussian 복귀 정책의 행동 분포를 적분한 합이다. 모두 FM 제안에서 Gaussian 제안을 뺀 점수로 정렬한다.',
          '', '주 지표는 qstar25의 실제 누적 Return에서 reward25와 disagree25를 각각 뺀 값이다. 정책 점수에는 알려진 전이표와 축 생성분포를 썼다. 실제 미래 축, 정답 규칙, 미래 행동 잡음은 입력하지 않았다. 최적 후속 가치는 순위 계산에만 쓰며 표에는 실제 복귀 결과를 기록했다. 95% 구간은 규칙과 반복을 교차 재표집했다. 반복 단위 구간과 중첩률은 대조·점검 CSV에 있다.']
    if e=='E18':
        lines[4]=f'[등록 원본](../../../../research/protocols/20261218_handoff.md) · [모든 시드·회차]({e}/curves.csv) · [짝지은 차이]({e}/contrasts.csv) · [검사]({e}/checks.csv) · [원자료](../raw/)'
        lines+=['GG와 FF는 각각 Gaussian과 FM을 계속 사용한다. FG와 GF는 5회 종료 후 서로 교체한다. E05의 목표 전용 Teacher 정책을 고정했다. 두 추정기 모두 실제로 실행된 전체 이력을 읽으며 회차마다 한 코드를 사용한다. FM은 Euler 16이다. 매 회차 예산을 복원하고 Cost가 예산을 초과한 회차 비율을 %로 표시한다.',
                '', '주 지표 late_return은 6–20회의 누적 Return이다. P는 전반을 G에서 F로 바꾼 효과, T는 후반을 G에서 F로 바꾼 효과다. P−T는 FG−GF이다. interaction은 FF−FG−GF+GG다. final5_return은 16–20회, total_return과 mean_cost, violation_pp는 1–20회 기준이다. 안전 기준은 두 분할에서 FG를 GG와 GF에 각각 비교했다.',
                '', '전반과 후반의 노출 길이가 다르며 후반 행동도 이력을 바꾼다. 추정기 간 순수한 정확도 차이나 정보량의 인과 효과로 해석할 수 없다. 과제 구간과 별도로 시드·과제 교차 재표집 결과는 대조 CSV의 cross_low와 cross_high에 있다.',
                '', f"이전 기기와 비교한 E05 ID 시드 42의 첫 회차 코드 최대 절대차는 G {float(checks[0]['replay42_ID_first_max']):.3g}, F {float(checks[1]['replay42_ID_first_max']):.3g}다. 전체 20회 결과와 길이가 일치한 과제는 각각 {100*float(checks[0]['replay42_ID_task_match']):.1f}%, {100*float(checks[1]['replay42_ID_task_match']):.1f}%다. 이번 실행에서 동일한 전반의 두 집단은 전반 결과와 6회차 시작 시점까지의 두 후보가 모두 일치했다."]
        streams=read(ROOT/'checks/E18-action-streams.json')
        lines+=['', '재현 범위 · 기존 A6000과 현 V100에서 첫 코드가 가까워도 폐루프 전체 궤적은 일치하지 않았다. 배치 크기도 바뀌었다. E05의 절대 점수와 직접 대조하지 않는다. 이번 네 조건은 같은 V100 프로그램에서 전환 시점의 선택만 바꿨다.',
                '', f"기존 42번 시드의 예산과 초기 키를 재생성해 확인했다. 이력을 고정한 ID·OOD 행동 {sum(r['rows'] for r in streams.values()):,}건에서 잡음 복원 후 행동 최대 절대차는 {max(r['max'] for r in streams.values()):.3g}다. [행동 검사](../checks/E18-action-streams.json) · [모든 회차 시작 코드 검사](../checks/E18-replay.json) · [검토 의견](../logs/E18-harness.txt)"]
    if e=='E10':
        lines+=['E04의 Goal 및 Raw Student 최종 모형, 8스텝마다 한 번 갱신. 매 회차 예산을 복원한다. 위반율은 각 회차별 C>B의 비율이다. original은 원본, resample은 같은 이력 재추출, exchange는 예산이 가까운 다른 과제, fixed는 첫 표본, stale은 한 갱신 전 표본, oracle은 정답이다. 교환과 재추출은 동일한 대체 잡음 인덱스를 사용한다. 교환은 별도 원본 기록에서 동일 회차·시점까지의 증거만 사용한다.',
        '', '행동과 z의 MSE는 원본 이력을 고정한 모든 유효 갱신에서 최초 갱신을 제외해 계산했다. 주 비교는 교환−재추출 행동 MSE와 재추출−교환 누적 Return이다. 입력 분포 이탈에 유의한다. 정답 코드는 진단용이다. 보상·비용·위반은 각 개입을 지속한 별도 주행 결과다.']
    lines+=['','구간은 5,000회 재표집한 과제 변동이다. 학습 시드 모집단의 불확실성은 반영하지 않는다.']
    review=ROOT/'logs'/f'{e}-review.txt'
    if e=='E18':
        lines+=['', '[설계 검토](../logs/pre-E18-review.txt) · '+('[결과 검토 기록](../logs/E18-review.txt)' if review.exists() else '독립 결과 검토 대기 중')]
    elif review.exists() and review.stat().st_size:
        lines+=['',f'[독립 검토 기록](../logs/{e}-review.txt) · [근거 검토](../../../../research/latent_value_20261218.md)']
    def table(names,rows):
        lines.extend(['','|'+'|'.join(names)+'|','|'+'---|'*len(names)])
        for row in rows:lines.append('|'+'|'.join(map(str,row))+'|')
    methods=list(dict.fromkeys(d['method'] for d in curves))
    for sp in ['ID','OOD']:
        lines.extend(['',f'## {sp} 주요 대조'])
        table(['조건','대조','지표','차이','95% 구간','시드별 차이'],
            [(d['arm'],d['baseline'],d['metric'],fmt(d['delta']),fmt(d['low'])+' ~ '+fmt(d['high']),
                ' / '.join(fmt(d['s'+str(s)]) for s in SEEDS[e])) for d in contrasts if d['split']==sp])
        fields=list(curves[0])[4:]
        mean=[r for r in curves if r['split']==sp and r['seed']=='mean']
        if e=='E09':
            lines+=['',f'### {sp} 16~20회 평균']
            table(['조건']+fields,[[m]+[fmt(sum(float(r[c]) for r in mean if r['method']==m)/5) for c in fields] for m in methods])
        else:
            lines+=['',f'### {sp} 최종 누적']
            table(['조건']+fields,[[r['method']]+[fmt(r[c]) for c in fields] for r in mean if int(r['k'])==k])
        lines+=['',f'### {sp} 회차별 평균']
        table(['조건','k']+fields,[[r['method'],r['k']]+[fmt(r[c]) for c in fields] for r in mean])
    links={m:[] for m in methods};verified=0
    for meta,rows in jobs(e):
        rec=ROOT/'reports/wandb'/(meta['id']+'.json')
        if rec.exists():
            receipt=read(rec)
            assert receipt['sha']==meta['config']['data_sha256'] and receipt['length']==len(rows)
            verified+=1
        links[meta['config']['method']].append(f"[s{meta['config']['seed']}]({link}/runs/{meta['id']})")
    axes='action_mse, valid_pct' if e=='E09' else 'cumulative_return' if e=='E17' else 'cumulative_return, mean_cost, cumulative_violation'
    lines+=['','## 로컬 W&B','',f'[프로젝트]({link})에서 config.comparison_suite = {e}-latent-1218 및 태그 latent-value, config.method로 그룹화. X축 ID/episode 또는 OOD/episode, 같은 분할의 {axes}를 선택한다. 업로드 검산 {verified}/{len(methods)*len(SEEDS[e])}개.']
    table(['조건','실행 링크'],[(m,' · '.join(row)) for m,row in links.items()])
    path=ROOT/'reports'/f'{e}.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(path)
    ready[e]=dict(file='reports/'+path.name,completed=when,verified=total,target=total)
    chat.store(ROOT/'ready.json',ready)
    summary=['# 실험 결과','', '[등록 원본](../../../research/protocols/20261218_latent.md) · [기존 E04](../transfer_interventions_1217/synthesis/reports/E04.md)','']
    for exp in ('E09','E17','E10','E18'):
        if exp=='E18' and exp not in ready:
            summary.append('- E18 · [실행 상태](E18-status.json)')
            continue
        summary.append(f'- [{exp}](reports/{exp}.md) · '+ready[exp]['completed'] if exp in ready else f'- {exp} · [실행 상태](status.json)')
    (ROOT/'REPORTS.md').write_text('\n'.join(summary)+'\n')
    print(path,verified)

if __name__=='__main__':
    with (ROOT/'refresh.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for e in sys.argv[1:]:render(e)
