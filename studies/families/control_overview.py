"""Summarize only verified, paired results. No pooled score across tasks."""
import json
from control_spec import ROOT, SOURCE, TASKS, out, eval_seed


def refresh():
    ready=json.loads((ROOT/'ready.json').read_text())
    lines=['# 조건부 제어기 전이 · E92–101','',
           '[실행 상태](CONTROL_STATUS.md) · [선행 Push 결과](E91.md) · [로컬 W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
           '시드 42·43·44. 회차 사이 이력 유지. 과제별 원 단위로 비교한다. 각 칸은 누적 Return / 평균 Cost / 회차 위반율(%)이다. —는 지표가 정의되지 않은 경우다.','',
           '|실험|과제|평가 시드|분할별 N|K×H|주대조|보조|','|---|---|---:|---:|---|---|---|']
    valid=[]
    for i,e in SOURCE.items():
        exp=f'E{i}'
        title,n,k,h,*_=TASKS[e]
        if exp in ready:
            verdict=json.loads((out(i)/'check.json').read_text())['verdict']
            ref=f'[{exp}]({exp}.md)'
            text=(ROOT/f'reports/{exp}.md').read_text()
            aux=text.split('**보조 판정 ',1)[1].split('**',1)[0]
            valid.append(i)
        else:
            ref,verdict,aux=exp,'검산 전','검산 전'
        lines.append(f'|{ref}|{title}|{eval_seed(e)}|{n}|{k}×{2 if e==90 else h}|{verdict}|{aux}|')
    lines+=['','주대조는 BCFM − FMStudent, 보조는 AdaptFM − BCFM. [판정 기준](E92/registered.md).','']
    for i in valid:
        title=TASKS[SOURCE[i]][0]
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
    dest=ROOT/'reports/CONTROL_RESULTS.md'
    temp=dest.with_suffix('.tmp')
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(dest)


if __name__=='__main__':
    refresh()
