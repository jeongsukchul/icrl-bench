"""Local completion reports. Never wait for W&B to make a verified result readable."""
from collections import defaultdict
from datetime import datetime
import json
from statistics import fmean
from zoneinfo import ZoneInfo

from evidence import ROOT, REPORT, SPLITS, write, sha
from catalog import PROJECT_URL, TOPIC, ES, all_runs, read, describe

TARGETS = {'E01':80,'E02':24,'E03':6,'E04':18,'E05':20,'E06':25,'E07':20,'E08':10}
PROTOCOL = dict(E01='interventions',E02='interventions',E03='interventions',E04='student_eval',
                E05='estimators',E06='noise',E07='matched_history',E08='matched_history')
CAUTION = {
    'E01':'주 비교는 첫 회차 Goal Teacher의 추정 코드와 독립 유효 코드다. 재생과 동일 이력 투영은 검산 조건이다.',
    'E02':'판정은 추정 입력에서 matched와 shuffle의 OOD 차이에 따른 확대 여부다. 시드 42는 파일럿이다.',
    'E03':'SCARED 30M과 이력 전용 27,000,600은 예산이 다르다. 참고선으로만 사용한다.',
    'E04':'주 비교는 8스텝 갱신 Student Goal − Student Raw다. Episode는 보조 조건이다. 참조 정책을 주 비교에 섞지 않는다.',
    'E05':'주 비교는 GMM4 − GMM1이다. FM 대조 및 ID 허용 조건을 따로 확인한다. 업데이트 813회, 한 회차에 한 표본이다.',
    'E06':'20회 과제의 첫 회차만 4회 반복했다. ID 독립 잡음과 독립 유효 목표가 주 비교다.',
    'E07':'사후 진단이다. FM − Gaussian의 후기 energy score를 비교한다. E05 주행을 재사용했다.',
    'E08':'사후 진단이다. GMM1 − GMM4 후기 energy가 음수면 GMM4가 더 부진하다. 원인은 아직 미확정이다.',
}
FILTER = {'E02':'DP-E02-estimated-1901','E04':'DP-E04-sample8-1801','E05':'DP-FrozenGoal-1217'}


def verdict(e,state):
    if e in ('E07','E08'):
        return ' · '.join(sp+' '+state['matched'][sp][e] for sp in SPLITS)
    return ' · '.join(k.removeprefix(e+'_')+' '+str(v) for k,v in state['rules'].items()
                      if k.startswith(e) and 'guard' not in k)


def curve(meta,rows):
    cfg=meta['config']
    return cfg['method'],cfg['seed'],rows


def episode_table(series,split,summary):
    lines=['|방법|k|Return|Cost|위반율|누적 Return|누적 Cost|평균 Cost|누적 회차 위반율|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method,values in sorted(series.items()):
        for k,group in enumerate(zip(*values),1):
            if summary and k!=len(values[0]):continue
            def mean(key):return fmean(row[split+'/'+key] for row in group)
            cells=[f'{mean(key):.3f}'+('%' if 'violation' in key else '')
                   for key in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation')]
            lines.append('|'+method+'|'+str(k)+'|'+'|'.join(cells)+'|')
    return lines


def paired(e):
    rows=[]
    for r in read('contrasts.csv'):
        a=describe(r['a'],42)
        if a['config']['experiment_id']!=e:continue
        b=describe(r['b'],42)
        label=a['config']['method']+' − '+b['config']['method']
        cells=[f"{float(r[x+'_mean']):+.3f} [{float(r[x+'_low']):+.3f}, {float(r[x+'_high']):+.3f}]" for x in 'RCV']
        rows.append(f"|{label}|{r['split']}|{r['k']}|"+'|'.join(cells)+'|')
    if not rows:return []
    return ['## 짝지은 차이','','학습 시드를 과제별로 먼저 평균한 뒤 256과제를 재표집했다. 대괄호는 모형을 고정한 95% 구간이다.','',
            '|대조|분할|k|Δ 누적 Return|Δ 평균 Cost|Δ 위반율 %p|','|---|---|---:|---:|---:|---:|',*rows,'']


def links(e,entries):
    group=defaultdict(list)
    for meta,rows in entries:
        cfg=meta['config']
        key=(meta['job_type'],cfg['method'],cfg['comparison_suite'])
        uid=meta['id']
        done=(REPORT/'wandb'/(uid+'.json')).exists()
        text=f"s{cfg['seed']}"
        group[key].append((cfg['seed'],f'[{text}]({PROJECT_URL}/runs/{uid})' if done else text+' 대기'))
    if e=='E04':
        for arm in ('goal','raw'):
            for seed in range(42,45):
                uid=f'dp1217e04train{arm}{seed}'
                key=('train','Student '+arm.title(),'DP-E04-training-1001')
                ready=(ROOT/'bw/training'/f'{arm}_s{seed}'/'metrics.jsonl').exists()
                group[key].append((seed,f'[s{seed}]({PROJECT_URL}/runs/{uid})' if ready else f's{seed} 대기'))
    job='diagnostic' if e in ('E07','E08') else 'eval'
    suite=FILTER.get(e,f'DP-{e}-{ES[e]}')
    lines=['## W&B에서 보기','',
           f'[프로젝트]({PROJECT_URL}) · [기록·필터 안내](../../../../../research/WANDB.md)',
           '',f'- Filter에서 config.experiment_id = {e}, Job Type = {job}, config.comparison_suite = {suite}를 선택한다.',
           '- Group by는 config.method로 지정한다. '+'시드 44만 보려면 config.seed = 44로 좁히고 그룹을 해제한다.',
           '- X축은 ID/episode 또는 OOD/episode다. '+
           ('같은 분할의 energy, corrected_mean_mse, variance, action_mse를 비교한다.' if job=='diagnostic'
            else '같은 분할의 cumulative_return, mean_cost, cumulative_violation을 함께 본다.'),
           '- 학습은 Job Type = train으로 분리한다. 학습량과 최종 평가 회차는 별도의 축이다.','']
    if e=='E05':
        lines+=['FM과 Gaussian만 볼 때 Tags에 compare-fm-gaussian을 추가한다. GMM4와 GMM1은 compare-gmm4-gmm1이다.','']
    if e=='E04':
        lines+=['학습 중에는 DP-E04-training-1001과 Job Type = train을 사용한다. 32과제 중간 검증과 최종 256과제를 분리한다.','']
    lines+=['|작업|방법|비교 집합|Run 직접 열기|','|---|---|---|---|']
    for (job,method,suite),items in sorted(group.items()):
        lines.append('|'+job+'|'+method+'|'+suite+'|'+' · '.join(v for _,v in sorted(items))+'|')
    return lines


def render(state):
    (REPORT/'reports').mkdir(exist_ok=True)
    groups=defaultdict(list)
    for run,rows in all_runs():
        groups[run['config']['experiment_id']].append((run,rows))
    ready=REPORT/'ready.json'
    prior=json.loads(ready.read_text()) if ready.exists() else {}
    now=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
    index=['# DarkPoint 가설별 보고서','',f'마지막 확인 {now} · [W&B 사용법](../../../../research/WANDB.md) · [연구 판단](../../../../research/SYNTHESIS.md) · [학습 상태](../reports/status.md) · [검토 대기열](queue.md)','',
           '최종 평가의 필수 방법과 시드를 모두 검산하면 해당 보고서가 열린다. W&B 기록을 기다리지 않는다. 판정은 등록 규칙의 출력이며 논문 주장은 독립 검토 후 정한다.','',
           '|보고서|가설별 진행|완료 시각|W&B 검증|','|---|---|---|---|']
    records={}
    for e,(topic,_,_,question) in TOPIC.items():
        entries=groups[e]
        tests=[(m,r) for m,r in entries if m['job_type']!='train']
        count=len(tests)
        by_method=defaultdict(list)
        for m,r in tests:
            name,seed,_=curve(m,r)
            by_method[name].append(seed)
        seeds=list(range(42,45 if e in ('E02','E03','E04') else 47))
        done=count==TARGETS[e] and all(sorted(x)==seeds for x in by_method.values())
        if e=='E04':
            done=done and len(state.get('student_files',[]))==12
        when=prior.get(e,{}).get('completed') or now if done else None
        records[e]=dict(completed=when,verified=count,target=TARGETS[e],file=f'reports/{e}.md')
        uploaded=sum((REPORT/'wandb'/(m['id']+'.json')).exists() for m,_ in entries)
        index.append(f"|[{e} · {topic}](reports/{e}.md)|{count}/{TARGETS[e]} 방법·시드|{when or '대기'}|{uploaded}/{len(entries)}|")
        page=[f'# {e} · {topic}','',question,'',CAUTION[e],'',
              f"[보고서 목록](../REPORTS.md) · [사전 조건](../../../../../research/protocols/20261217_{PROTOCOL[e]}.md) · [시드별 곡선](../episodes.csv) · [W&B](#wb에서-보기)",'',
              f"평가 시드 {ES[e]}, 학습 {seeds[0]}–{seeds[-1]}, ID·OOD 각각 256과제. H=75, K=20. "+
              ('첫 회차에 한정한다.' if e=='E06' else '회차 간 이력을 유지하고 예산을 매회 복원한다.'),'']
        if done:
            page += [f'**검산 완료 {when}**','',verdict(e,state),'']
            if e=='E05':
                page+=['ID 기준은 FM 대 GMM4만 충족한다. FM 대 Gaussian의 OOD Return이 높아도 이 비교의 권고 기준은 충족하지 못했다.','']
            if e in ('E07','E08'):
                page+=['[동일 이력 네 출처와 시드별 차이](../matched.md) · [사후 분해](../decomposition.md) · [E05의 실제 주행](E05.md)',
                       '', '추론을 다시 계산했으며 추가 행동은 실행하지 않았다. 모든 주행 수치는 원래 E05의 해당 출처에만 속한다.','']
                for sp in SPLITS:
                    page+=[f'## {sp} 16–20회','','|추정기|Energy|평균 MSE|표본 MSE|분산|행동 MSE|','|---|---:|---:|---:|---:|---:|']
                    for name in sorted(by_method):
                        pool=[v for m,r in tests if m['config']['method']==name for v in r[15:]]
                        cells=[f"{fmean(v[sp+'/'+field] for v in pool):.4f}" for field in ('energy','corrected_mean_mse','sample_mse','variance','action_mse')]
                        page.append('|'+name+'|'+'|'.join(cells)+'|')
                    page+=['']
            else:
                actual=defaultdict(list)
                for m,r in tests:actual[m['config']['method']].append(r)
                page+=['회차별 위반은 C>B이며 누적 위반율은 지금까지 완료한 회차 중 위반 비율이다. 시드에 같은 가중치를 준다.','']
                for sp in SPLITS:
                    page += [f'## {sp} 마지막 회차와 누적값','',*episode_table(actual,sp,True),'']
                page+=paired(e)
        else:
            page += [f'**검산 대기 {count}/{TARGETS[e]}** · 기준 정책도 수에 포함한다. 일부 시드로 판정하지 않는다.','']
        page+=links(e,entries)
        if done and e not in ('E07','E08'):
            for sp in SPLITS:
                page+=['',f'## {sp} 모든 회차와 누적값','',*episode_table(actual,sp,False)]
        write(records[e]['file'],'\n'.join(page))
    index+=['','시각은 이 시스템으로 처음 검산한 시각이다. W&B 열은 저장된 고정 길이 기록으로, 실시간 학습 스트림은 E04 안에서 별도로 연결한다.']
    write('REPORTS.md','\n'.join(index))
    write('ready.json',json.dumps(records,indent=2,ensure_ascii=False))
