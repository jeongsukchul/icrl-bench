"""Summarize only verified, paired results. No pooled score across tasks."""
import json
from control_spec import ROOT, SOURCE, TASKS, out, eval_seed


def refresh():
    ready=json.loads((ROOT/'ready.json').read_text())
    lines=['# Conditional controller transfer · E92–101','',
           '[Run status](CONTROL_STATUS.md) · [Preceding Push result](E91.md) · [Local W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
           'Seeds 42·43·44. History kept between episodes. Compared in the original units of each task. Each cell is cumulative Return / mean Cost / episode violation rate (%). — means the metric is undefined.','',
           '|Experiment|Task|Evaluation seed|N per split|K×H|Primary contrast|Secondary|','|---|---|---:|---:|---|---|---|']
    valid=[]
    for i,e in SOURCE.items():
        exp=f'E{i}'
        title,n,k,h,*_=TASKS[e]
        if exp in ready:
            verdict=json.loads((out(i)/'check.json').read_text())['verdict']
            ref=f'[{exp}]({exp}.md)'
            text=(ROOT/f'reports/{exp}.md').read_text()
            aux=text.split('**Secondary verdict ',1)[1].split('**',1)[0]
            valid.append(i)
        else:
            ref,verdict,aux=exp,'before check','before check'
        lines.append(f'|{ref}|{title}|{eval_seed(e)}|{n}|{k}×{2 if e==90 else h}|{verdict}|{aux}|')
    lines+=['','The primary contrast is BCFM − FMStudent, the secondary is AdaptFM − BCFM. [Verdict criteria](E92/registered.md).','']
    for i in valid:
        title=TASKS[SOURCE[i]][0]
        lines+=[f'## [E{i} {title}](E{i}.md) · [All episodes](E{i}/episodes.md)','',
                '|Method|ID|OOD|','|---|---:|---:|']
        tab={}
        for row in (out(i)/'episodes.md').read_text().splitlines():
            if '|All|' not in row:continue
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
