"""Summarize only verified, paired results. No pooled score across tasks."""
import json
import csv
from feedback_spec import ROOT, ENV, TASKS, out, eval_seed, trainfile, SEEDS


def refresh():
    ready=json.loads((ROOT/'ready.json').read_text())
    lines=['# Estimated-code distillation · E102–112','',
           '[Run status](FEEDBACK_STATUS.md) · [Preceding Push result](E91.md) · [Local W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
           'Seeds 42·43·44. History kept between episodes. Compared in the original units of each task. Each cell is cumulative Return / mean Cost / episode violation rate (%). — means the metric is not defined.','',
           '|Experiment|Task|Evaluation seed|N per split|K×H|Primary contrast|Auxiliary OOD ΔReturn|','|---|---|---:|---:|---|---|---|']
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
            ref,verdict,aux=exp,'before verification','before verification'
        lines.append(f'|{ref}|{title}|{eval_seed(e)}|{n}|{k}×{2 if e==90 else h}|{verdict}|{aux}|')
    lines+=['','The primary contrast is EstFM − AdaptFM, and the auxiliary one is EstFM − VisitFM on the same visits. [Verdict criteria](E102/registered.md).','']
    lines+=['## FM action sensitivity and change in OOD cumulative Return','',
            'The mean squared distance of the actions or action probabilities for two FM samples on the same training history and observation. The seed mean of each method was divided by the existing Adapt mean. Raw scores of different tasks are not combined. Raw reward and safety data are in the tables below.',
            '','|Task|Visit / Adapt|Est / Adapt|Visit − Adapt ΔR|Est − Visit ΔR|Est − Adapt ΔR|','|---|---:|---:|---:|---:|---:|']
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
    dest=ROOT/'reports/FEEDBACK_RESULTS.md'
    temp=dest.with_suffix('.tmp')
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(dest)


if __name__=='__main__':
    refresh()
