"""Read verified E22 data and render the full local report and publication links."""
import datetime,os
from zoneinfo import ZoneInfo
from settings import *
from tables import read_rows
from publish_results import LINK,SUITE,jobs


def render():
    integrity()
    valid=read(REPORT/'verified.json')
    assert valid['inputs']==sha(ROOT/'checks/inputs.json')
    assert read(REPORT/'independent.json')['checked']
    for folder,files in [(REPORT,valid['tables']),(ROOT/'raw',valid['files']),(REPORT,read(REPORT/'supplement.json'))]:
        for f,h in files.items(): assert sha(folder/f)==h
    assert len(valid['files'])==20
    ready=read(ROOT/'ready.json')
    now=datetime.datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
    when=ready.get('E22',{}).get('completed',now)
    verdict=' · '.join(k+' '+v for k,v in valid['verdict'].items())
    review=ROOT/'checks/E22-review.md'
    status='[Fable high 결과 검토](../checks/E22-review.md)' if review.is_file() and review.stat().st_size else '결과 독립 검토 대기'
    def rows(name):return read_rows(REPORT/(name+'.csv'))
    curves=rows('curves')
    checks=rows('checks')
    details=rows('discovery')
    def fmt(v,d=4):return f'{float(v):.{d}f}'
    def avg(records,*keys):
        return [fmt(np.mean([float(r[k]) for r in records])) for k in keys]
    doc=['# E22 · DarkPoint · 첫 행동의 분산을 맞춘 Gaussian과 FM','',
       f'**검산 완료 {when}** · **{verdict}** · 20/20묶음, 누락 시드 없음','',
       '[사전 등록](../../../../research/protocols/20261218_action_match.md) · [보조 진단](../../../../research/protocols/20261218_action_readback.md) · [설계 검토](../checks/design.md) · '+status,'',
       '동결 Goal Teacher와 기존 추정기 5쌍을 사용했다. 학습 시드 42–46, 새 평가 시드 2026122322, ID와 OOD 각각 공통 512과제다. K=20, H=75. 회차 간 이력을 유지하고 매회 예산을 복원했다. 회차 위반율은 C>B 비율이다. 신규 학습은 없다. 실제 평가 전이는 총 '+format(sum(int(r['transitions']) for r in details),',')+'개다.','',
       '[시드별 전 회차](E22/curves.csv) · [대조](E22/contrasts.csv) · [분산 진단](E22/checks.csv) · [원자료](../raw/) · [검산](E22/independent.json)','',
       '1–5회는 전부 Gaussian이다. 5회까지 목표를 발견한 과제는 계속 Gaussian으로 실행했다. 나머지 과제는 6–20회 동안 해당 방법을 유지하고 회차 시작마다 새 표본 하나를 뽑았다. 네 방법 모두 직접 주행했다.','',
       '- GG는 기본 Gaussian, GateFM은 FM Euler 16이다.',
       '- ActionG는 Gaussian의 평균을 중심으로 코드 잔차를 조정한 뒤 기존 decoder 및 actor를 실행했다.',
       '- HeadG는 기본 Gaussian을 유지하고 매 스텝 actor의 tanh 이전 평균과 중앙 코드에서 계산한 평균의 차이를 확대했다. 정책 출력을 바꾸는 보조 대조다.','',
       '두 조정 방법은 같은 공개 관측과 이력에서 256개씩 뽑아 첫 행동 a = tanh(μ + σ ε)의 두 축 분산합을 FM에 맞췄다. 검사 256개와 실행 난수는 따로 뽑았다. 두 방법 모두 FM의 분산을 참조한다. 이 검사는 회차 시작의 분산 크기만 다룬다. 방향, 분포 형태, 평균, 후속 방문 상태가 달라질 수 있다.','']
    if (REPORT/'summary.png').exists():doc+=['![E22 결과](E22/summary.png)','']
    def table(head,body):
        doc.extend(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|'])
        for line in body: doc.append('|'+'|'.join(map(str,line))+'|')
        doc.append('')
    def capture(d):
        return [d['method'],d['k'],*[fmt(d[k])+('%' if 'violation' in k else '') for k in
                  ('reward','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation')]]
    header=['방법','k','Return','Cost','위반율','누적 Return','누적 Cost','평균 Cost','누적 회차 위반율']
    def per_split(sp):
        return [r for r in curves if r['split']==sp and r['seed']=='mean']
    for sp in SPLITS:
        doc+=['## '+sp+' · 20회 결과','']
        table(header,[capture(r) for r in per_split(sp) if r['k']=='20'])
    doc+=['## GateFM에서 대조군을 뺀 차이','',
          'R은 누적 Return, C는 회차 평균 Cost, V_pp는 회차 위반율 차이(%p)다. 학습 시드와 과제를 교차 재표집한 5,000회 중앙 95% 구간이다. 주 대조는 OOD의 GateFM − ActionG다. 안전 판정은 점추정 기준이며 조기 성공 시 노출 시간도 짧아진다.','']
    table(['분할','대조','지표','차이','95% 구간','시드 42 / 43 / 44 / 45 / 46'],
        ([r['split'],r['base'],r['metric'],fmt(r['delta']),fmt(r['low'])+' ~ '+fmt(r['high']),
          ' / '.join(fmt(r['s'+str(s)]) for s in SEEDS)] for r in rows('contrasts')))
    doc+=['## 독립 표본으로 검증한 첫 행동 분산','',
        '5회까지 미발견인 과제의 후반 15회가 대상이다. 조정 G의 이력마다 FM의 조건부 분산을 다시 계산했다. 비율은 G/F다. 각 분할에서 중앙값과 합의 비가 모두 0.90–1.10, 상하한 도달 5% 이하, 무효 0이 일치 기준이다. tanh(μ)는 actor 자체의 잡음을 제외한다.','']
    for title,items in [('6–20회 · 각자 방문한 이력',checks),('6회 · 완전히 동일한 전반 이력',rows('k6'))]:
        doc+=['### '+title,'']
        table(['분할','방법','시작 수','G','FM','비율 중앙값','합의 비','사분위 범위','범위 내 %','배율 중앙값','한계 %','해 미포착 %','무효','tanh(μ) 비'],
           ([r['split'],r['method'],r['n'],*[fmt(r[f]) for f in ('vg','vf','median','ratio')],
             fmt(r['q25'])+' ~ '+fmt(r['q75']),*[fmt(r[f]) for f in ('within','scale','boundary','no_bracket')],r['invalid'],
             fmt(r['meanvar'])] for r in items if r['seed']=='pooled'))
    doc+=['### 6–20회 · 방향과 포화','',
        '포화는 행동 절댓값이 0.95보다 큰 좌표의 비중이다. 절단은 decoder가 좌표를 자른 비중이다. 배율 격자에 해가 없는 이력도 가장 가까운 배율로 포함했다.','']
    table(['분할','방법','x 비','y 비','행동 평균 거리','G 포화 %','FM 포화 %','G 코드 노름','FM 코드 노름','G 절단 %','FM 절단 %'],
           ([r['split'],r['method'],*[fmt(r[f]) for f in ('x_ratio','y_ratio','mean_distance','g_sat','f_sat','g_norm','f_norm','g_clip','f_clip')]]
             for r in checks if r['seed']=='pooled'))
    doc+=['## 탐색과 실제 행동','',
        '[시드별 기록](E22/discovery.csv) · [6회 진단](E22/k6.csv) · [회차·15스텝별 실제 행동](E22/executed.csv)','',
        '후반 첫 발견율과 후반 R은 5회 미발견 과제에서, 반복 성공 수는 5회까지 발견했던 과제에서 측정했다. 실행 분산은 미발견 과제의 실제 환경 입력을 모아 시드별로 분산합을 계산하고 동일 가중했다. 과제별 평균 차이와 방문 상태, 조기 종료도 영향을 준다.','']
    def parts(items):
        for sp in SPLITS:
            for m in METHODS:
                yield sp,m,[r for r in items if (r['split'],r['method'])==(sp,m)]
    table(['분할','방법','5회 발견 %','20회 발견 %','후반 첫 발견 %','후반 R','반복 성공','6회 첫 행동 분산','후반 전체 분산','전체 Cost/step'],
        ([sp,m,*avg(rs,'hit5','hit20','new_hit','tail_r','repeat','step6_var','act_var','cost_per_step')] for sp,m,rs in parts(details)))
    windows=('1-15','16-30','31-45','46-60','61-75')
    table(['분할','방법',*windows],([sp,m,*[avg([r for r in rs if r['window']==w],'act_var')[0] for w in windows]]
         for sp,m,rs in parts([v for v in rows('executed') if v['k']=='6-20'])))
    for sp in SPLITS:
        doc+=['## '+sp+' · 전 회차','']
        table(header,map(capture,per_split(sp)))
    doc+=['## 재현성','',
      '초기 개발 재생은 첫 행동의 수치 차이로 E20과 다른 경로를 만들었다. 보정 연산을 분리한 뒤 기존 256과제의 보상·비용·길이, 후보 코드 및 난수를 재현했다. 본 평가에는 수정 후 구현만 사용했다. 모든 실제 분기의 전반 행동과 공개 이력, 6회 시작 후보를 검산했다.','',
      '[개발 검사](../checks/replay.json) · [초기 차이](../checks/dev1/comparison.json) · [원인 검토](../checks/dev-review.md) · [가중치](../checks/weights.json) · [평가 중복 점검](../checks/goal_overlap.json)','']
    links={m:[] for m in METHODS}
    uploaded=0
    for meta,run in jobs():
        c=meta['config']
        rec=ROOT/'reports/wandb'/(meta['id']+'.json')
        if rec.exists():
            assert read(rec)['sha']==c['data_sha256'] and read(rec)['length']==20
            links[c['method']].append(f"[s{c['seed']}]({LINK}/runs/{meta['id']})")
            uploaded+=1
        else: links[c['method']].append(f"s{c['seed']} 대기")
    doc+=['## 로컬 W&B','',f'[프로젝트]({LINK}) · {uploaded}/20개 확인. config.comparison_suite = {SUITE}, config.experiment_id = E22, job_type = eval이다. config.method로 묶고 ID/episode 및 OOD/episode를 X축으로 선택한다. 같은 분할의 cumulative_return, mean_cost, cumulative_violation을 비교한다. ratio와 median은 두 보정군의 전체 후반 검사 요약으로 마지막 행에만 있다.','']
    table(['방법','확인된 실행'],[(m,' · '.join(links[m])) for m in METHODS])
    path=ROOT/'reports/E22.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(doc)+'\n')
    tmp.replace(path)
    ready['E22']=dict(file='reports/E22.md',completed=when,verified=20,target=20)
    store(ROOT/'ready.json',ready)
    (ROOT/'REPORTS.md').write_text('# E22 · DarkPoint\n\n[결과와 전체 회차](reports/E22.md) · '+when+' · '+verdict+'\n')
    print(when,verdict,uploaded)
if __name__=='__main__':
    os.umask(0o077)
    render()
