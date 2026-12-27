"""Summarize only verified, paired results. No pooled score across tasks."""
import json
import csv
from feedback_spec import ROOT, ENV, TASKS, out, eval_seed, trainfile, SEEDS


def refresh():
    ready=json.loads((ROOT/'ready.json').read_text())
    lines=['# 추정 코드 증류 · E102–112','',
           '[실행 상태](FEEDBACK_STATUS.md) · [선행 Push 결과](E91.md) · [로컬 W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
           '시드 42·43·44. 회차 사이 이력 유지. 과제별 원 단위로 비교한다. 각 칸은 누적 Return / 평균 Cost / 회차 위반율(%)이다. —는 지표가 정의되지 않은 경우다.','',
           '|실험|과제|평가 시드|분할별 N|K×H|주대조|보조 OOD ΔReturn|','|---|---|---:|---:|---|---|---|']
    valid=[]
    for i,e in ENV.items():
        exp=f'E{i}'
        title,n,k,h,*_=TASKS[e]
        if exp in ready:
            verdict=json.loads((out(i)/'check.json').read_text())['verdict']
            ref=f'[{exp}]({exp}.md)'
            text=(ROOT/f'reports/{exp}.md').read_text()
            aux=next(x.split('|')[3] for x in text.splitlines() if x.startswith('|EstFM − VisitFM|OOD|'))
            valid.append(i)
        else:
            ref,verdict,aux=exp,'검산 전','검산 전'
        lines.append(f'|{ref}|{title}|{eval_seed(e)}|{n}|{k}×{2 if e==90 else h}|{verdict}|{aux}|')
    lines+=['','주대조는 EstFM − AdaptFM, 보조는 동일 방문에서 EstFM − VisitFM. [판정 기준](E102/registered.md).','']
    lines+=['## FM 행동 민감도와 OOD 누적 Return 변화','',
            '동일한 훈련 이력과 관측에서 두 FM 표본에 대한 행동 또는 행동 확률의 제곱 거리 평균이다. 각 방법의 시드 평균을 기존 Adapt 평균으로 나눴다. 서로 다른 과제의 원점수는 합치지 않는다. 보상과 안전 원자료는 아래 표에 함께 있다.',
            '','|과제|Visit / Adapt|Est / Adapt|Visit − Adapt ΔR|Est − Visit ΔR|Est − Adapt ΔR|','|---|---:|---:|---:|---:|---:|']
    for i in valid:
        with (out(i)/'paired.csv').open() as f:
            values={(v['method'],v['reference']):float(v['delta']) for v in csv.DictReader(f)
                    if v['split']=='OOD' and v['metric']=='return'}
        records=[json.loads(trainfile(i,s,m).read_text()) for m in ('VisitFM','EstFM') for s in SEEDS]
        base=sum(v['base']['energy'] for v in records[:3])
        rel=['—' if not base else f"{sum(v['probe']['energy'] for v in records[j:j+3])/base:.2%}" for j in (0,3)]
        change=[f'{values[key]:+.4f}' for key in [('VisitFM','AdaptFM'),('EstFM','VisitFM'),('EstFM','AdaptFM')]]
        lines.append(f'|[{TASKS[ENV[i]][0]}](E{i}/sensitivity.md)|'+'|'.join(rel+change)+'|')
    lines.append('')
    for i in valid:
        title=TASKS[ENV[i]][0]
        lines+=[f'## [E{i} {title}](E{i}.md) · [모든 회차](E{i}/episodes.md)','',
                '|방법|ID|OOD|','|---|---:|---:|']
        tab={}
        for row in (out(i)/'episodes.md').read_text().splitlines():
            if '|전체|' not in row:continue
            sp,_,m,_,_,_,_,r,_,c,v,*_=row.strip('|').split('|')
            tab.setdefault(m,{})[sp]=f'{r} / {c} / {v}'
        for m,values in tab.items():
            lines.append(f"|{m}|{values['ID']}|{values['OOD']}|")
        lines.append('')
    dest=ROOT/'reports/FEEDBACK_RESULTS.md'
    temp=dest.with_suffix('.tmp')
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(dest)


if __name__=='__main__':
    refresh()
