"""Generate independently checked completion documents and reuse the project's one-shot ledger."""
import fcntl, sys, os
from datetime import datetime
from zoneinfo import ZoneInfo
from config_next import ROOT, D, read, sha, store, EVAL, SEEDS
from local_runs import jobs, LINK, SUITE
from tables import read_rows
import notify_chat as chat

def stamp():
    return datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')

def render(exp):
    if exp=='E20':
        from lineage import validate_replay
        validate_replay()
    folder=ROOT/'reports'/exp
    valid=read(folder/'verified.json')
    for parent,files in [(folder,valid['tables']),(ROOT/'raw',valid['files'])]:
        for f,h in files.items():assert sha(parent/f)==h
    assert read(ROOT/'checks/goal_overlap.json')['overlap']==0
    assert read(folder/'independent.json')['checked']
    curves=read_rows(folder/'curves.csv')
    contrasts=read_rows(folder/'contrasts.csv')
    checks=read_rows(folder/'checks.csv')
    probe=exp=='E19'
    ready=read(ROOT/'ready.json')
    when=ready.get(exp,{}).get('completed') or stamp()
    verdict=' · '.join(k+' '+v for k,v in valid['verdict'].items())
    name='지금까지 발견하지 못한 목표의 선형 복원' if probe else '발견 여부에 따른 추정기 선택'
    review=ROOT/'checks'/f'{exp}-review.md'
    review_status=f'[Fable high 검토](../checks/{exp}-review.md)' if review.exists() and review.stat().st_size else '결과 독립 검토 대기'
    n=len(valid['files'])
    doc=[f'# {exp} · DarkPoint · {name}', '',f'**검산 완료 {when}** · **{verdict}** · {n}/{n}개 파일','',
      f'[최초 기준](../../../../research/protocols/20261218_latent_next.md) · [실행 등록](../../../../research/protocols/20261218_latent_run.md) · [사전 검토](../checks/design-review.md) · {review_status}','',
      f'학습 시드 42–{max(SEEDS[exp])}, 평가 {EVAL[exp]}, ID와 OOD 각각 {256 if probe else 512}과제. K=20, H=75. 과제 안에서 회차가 바뀌어도 이력을 유지한다. 원래 예산을 매회 복원하고 C>B인 회차 비율을 %로 표시했다. 신규 정책 학습 0회.','',
      f'[시드별 전 회차]({exp}/curves.csv) · [대조와 95% 구간]({exp}/contrasts.csv) · [검사]({exp}/checks.csv) · [원자료](../raw/) · [검산]({exp}/independent.json)','']
    if (folder/'summary.png').exists():
        doc.extend([f'![{exp} 주요 대조]({exp}/summary.png)',''])
    def table(headers,rows):
        doc.extend(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|'])
        for row in rows:doc.append('|'+'|'.join(str(x) for x in row)+'|')
        doc.append('')
    def fmt(v):
        try:return f'{float(v):.4f}'
        except (ValueError,TypeError):return str(v)
    methods=list(dict.fromkeys(r['method'] for r in curves))
    if probe:
        doc.extend(['## E19 · 동일 주행에서 읽은 정보','',
        'Goal과 Raw 각각에서 기존 E04 Student의 원형만 주행했다. E10 ID 256과제의 보상·비용·길이를 시드별로 재현했다. 이 자료로 고정한 선형 회귀를 새 과제에 적용했다. 주 분석은 k=2–5 중 이전 회차까지 미발견인 행이며 과제별 총 가중치가 같다. h는 Student 이력, z는 추정 코드, e는 공개 증거다. h_true는 정답 코드 양성 대조, h_donor는 다른 과제 코드로 재적합한 대조다. 아래 정책 주행 지표는 각 Student의 여섯 probe가 공유한다.','',
        '개선율은 100 × (1 − 방법 MSE / 대조 MSE)다. 양수일수록 오차가 작다. 5,000회 과제 재표집 구간은 적합된 회귀와 donor 배정에 조건부다. 상수보다 h가 나쁜 경우에는 분포 이동과 과적합에 주의한다. 미발견 집단은 회차별로 바뀐다. 선형 이득 기각으로 비선형 정보나 행동 가치를 판정할 수 없다.','',
        '[성공 경험별 과제 수와 MSE](E19/subgroups.csv)',''])
        for tag in ['goal','raw']:
            row=next(r for r in contrasts if r['student']==tag and r['arm']=='h' and r['base']=='constant' and r['split']=='OOD')
            if float(row['delta'])<0:
                doc.extend([f"**{tag} 주의** · OOD에서 h의 MSE는 개발 평균 상수 예측보다 {abs(float(row['delta'])):.2f}% 높았다. h 대비 개선은 이 기준선과 함께 해석한다.",''])
        if 'warnings' in valid:
            nbad=valid['warnings']['history_worse_than_dev_average']
            doc.extend([f'전체 12개 시드·분할·Student 조합 중 {nbad}개에서 h의 주 분석 오차가 개발 평균보다 컸다. k=2–5의 미발견 행에서만 학습한 회귀를 발견 후에 그대로 적용한 표는 외삽 결과다. 이후 정보량의 직접적인 척도로 쓰지 않는다.', '',
                        '### 사후 점검 · 회귀를 거치지 않은 z 자체의 정답 대비 MSE','',
                        '[집계 범위](../../../../research/protocols/20261218_E19_readback.md) · [시드별 전체](E19/direct_z_readback.csv). 표준화한 단일 코드의 좌표별 MSE다. 0은 학습 코드 평균이다. 확률분포의 보정 점수와 구분한다. 회차별 발견 대상과 이력의 구성이 달라 인과 효과를 추정하지 않는다.',''])
            direct=read_rows(folder/'direct_z_readback.csv')
            def grouped():
                for sp in ('ID','OOD'):
                    for tag in ('goal','raw'):
                        for subset in ('pre2to5','pre6to20','post6to20'):
                            group=[r for r in direct if (r['split'],r['student'],r['subset'])==(sp,tag,subset)]
                            assert len(group)==3
                            yield [sp,tag,subset,*[fmt(sum(float(r[f]) for r in group)/3) for f in ('mse','donor_mse','zero_mse')]]
            table(['분할','Student','구간','추정','교환','0'],grouped())
            doc+=['### 등록된 주 분석 · 목표 좌표 선형 회귀','']
        def probe_rows():
            for sp in ['ID','OOD']:
                for m in methods:
                    subset=[r for r in checks if r['split']==sp and r['student']+'_'+r['probe']==m]
                    avg=lambda f:sum(float(r[f]) for r in subset)/len(subset)
                    yield [sp,m,*[fmt(avg(k)) for k in ['goal_mse','constant_mse','code_mse','direction_mse']],
                           '/'.join(r['test_tasks'] for r in subset)]
        table(['분할','입력','목표 MSE','상수 MSE','정답 코드 MSE','방향 MSE','유효 과제 수'],probe_rows())
    else:
        doc.extend(['## E20 · 주행과 파생 대조','',
        '동결 Goal Teacher로 1–5회는 모두 Gaussian이다. 이후 GG는 Gaussian 유지, GF는 FM Euler 16이다. Gate는 5회까지 한 번이라도 성공했으면 G, 미발견이면 F를 이후 모든 회차에 사용한다. Reverse는 반대 배정 검산이다. RandomRate는 시드와 분할마다 F 비율을 맞춘 무작위 배정의 기대값이다. Gate와 Reverse는 동일 전반을 확인한 후 실제 후반 경로 전체로 계산했다. SpreadG는 미발견 시 F에 표본 분산을 맞춘 G로 직접 주행했다.','',
        '주 대조는 Gate − RandomRate의 OOD 누적 Return이다. 5,000회 시드·과제 교차 재표집 구간을 주 판정에 사용한다. 과제만 재표집한 결과도 CSV에 남겼다. 평균 Cost와 회차 위반율 기준은 20회 전체의 점추정으로 독립 판정한다. 분산 대조는 주 대조 지지 후에만 검정한다. 발견 신호의 인과성, FM의 다봉성 또는 Student 성능을 이 결과로 확정하지 않는다.',''])
        doc+=['[발견·재방문과 실행시간](E20/discovery.csv). ratio_median은 조정에 사용하지 않은 별도 표본의 decode 후 분산합 비율이다. clip_pct는 배율 제한에 걸린 비율이다.','']
        table(list(checks[0].keys()),([fmt(v) for v in r.values()] for r in checks))
        doc.extend(['**판정 해석** · OOD에서 조정 G와 F의 분산합 비율 중앙값이 0.89793으로 사전 하한 0.90을 통과하지 못했다. 조건부 선택 효과와 FM 자체 효과를 구별한다. 성공 시 일찍 종료하므로 회차당 Cost 감소가 시간당 위험 노출 감소를 보장하지 않는다.', '',
                    '검토 직후 E20 재생 영수증과 원본 평가기·등록문·E18의 해시를 다시 비교하고, 분석과 발행 시 이를 필수로 검사하도록 추가했다. 시뮬레이터와 평가 코드는 그대로 유지했다.', ''])
        extra=read_rows(folder/'discovery.csv')
        def findings():
            for sp in ('ID','OOD'):
                for m in methods:
                    items=[r for r in extra if r['split']==sp and r['method']==m]
                    yield [sp,m,*[fmt(sum(float(r[key]) for r in items)/len(items)) for key in
                        ('missed_before','hit5_pct','hit20_pct','discovered_after_miss_pct','repeat_after_hit')]]
        doc+=['### 탐색과 재방문','', '발견율의 분모는 과제 수다. 후반 첫 발견은 전반 미발견 과제, 후반 반복 성공 수는 전반에 발견한 과제에서 집계한다. 시드별 평균을 같은 가중치로 합친다.','']
        table(['분할','방법','첫 발견 이전 실패 수','5회 발견율(%)','20회 발견율(%)','후반 첫 발견율(%)','후반 반복 성공 수'],findings())
    doc+=['## 대조','']
    table(['분할','정책','방법','대조','지표','차이','95% 구간','시드별 차이'],(
        [r['split'],r.get('student','Goal'),r['arm'],r['base'],r['metric'],fmt(r['delta']),
        fmt(r['low'])+' ~ '+fmt(r['high']),' / '.join(fmt(r['s'+str(s)]) for s in SEEDS[exp])] for r in contrasts))
    def capture(r):
        return [r['method'].split('_')[0] if probe else r['method'],r['k'],*[fmt(r[f])+('%' if 'violation' in f else '') for f in ('reward','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation')]]
    headers=['방법','k','Return','Cost','위반율','누적 Return','누적 Cost','평균 Cost','누적 회차 위반율']
    for sp in ('ID','OOD'):
        data=[r for r in curves if r['seed']=='mean' and r['split']==sp and (not probe or r['method'] in ('goal_h','raw_h'))]
        doc.extend([f'## {sp} · 20회',''])
        table(headers,[capture(r) for r in data if r['k']=='20'])
        doc.extend([f'### {sp} · 전 회차',''])
        table(headers,[capture(r) for r in data])
    links={m:[] for m in methods}
    uploaded=0
    for meta,rows in jobs(exp):
        rec=ROOT/'reports/wandb'/(meta['id']+'.json')
        c=meta['config']
        if rec.exists():
            assert read(rec)['sha']==c['data_sha256'] and read(rec)['length']==20
            links[c['method']].append(f"[s{c['seed']}]({LINK}/runs/{meta['id']})")
            uploaded+=1
        else: links[c['method']].append(f"s{c['seed']} 대기")
    doc+=['## 로컬 W&B','',f'[프로젝트]({LINK}) · {uploaded}/{len(methods)*len(SEEDS[exp])}개 확인. config.comparison_suite = {SUITE}, config.experiment_id = {exp}, job_type = {"diagnostic" if probe else "eval"}. config.method로 그룹화하고 ID/episode와 OOD/episode 각각에 cumulative_return, mean_cost, cumulative_violation을 표시한다.']
    if probe: doc+=['prehit_k2_5_goal_mse는 마지막 행에 요약한 주 지표다. goal_mse 곡선은 각 회차의 전체 과제 기준이다.']
    doc.append('')
    table(['방법','확인된 실행'],[(m,' · '.join(links[m])) for m in methods])
    path=ROOT/'reports'/f'{exp}.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(doc)+'\n')
    tmp.replace(path)
    ready[exp]=dict(file=f'reports/{exp}.md',completed=when,verified=n,target=n)
    store(ROOT/'ready.json',ready)
    index=['# DarkPoint · E19와 E20','','[실행 등록](../../../research/protocols/20261218_latent_run.md) · [상태](status.json)','']
    for k in SEEDS:
        index.append(f"- [{k}](reports/{k}.md) · "+ready[k]['completed'] if k in ready else f'- {k} · 검산 대기')
    (ROOT/'REPORTS.md').write_text('\n'.join(index)+'\n')
    print(exp,verdict,uploaded)

if __name__=='__main__':
    os.umask(0o077)
    with (ROOT/'report.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        render(sys.argv[1])
