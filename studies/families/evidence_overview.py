"""Read-only numerical synopsis of completed P0/P1 studies. No selection over seeds."""
import json,time
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from evidence_spec import *

def render():
    when=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%m-%d %H:%M KST')
    lines=['# P0·P1 public memory comparison','',f'Aggregated {when}. The two stages of each task have different evaluation seeds. Seeds 42–44. History kept across episodes, budget restored every episode. Alchemy chooses only once out of the two actions. Task counts are given per split.','',
           '[Pre-registration](../../../research/protocols/20261221_evidence_access.md) · [Local W&B](http://127.0.0.1:8080/sukchul/icrl-bench). Filter by experiment_id, then group by method. Results show verified rows only.','',
           '|No.|Procedure|Task|Evaluation|Count|K × H|Stored files|Status|','|---|---|---|---|---|---|---|---|']
    ready=json.loads((ROOT/'ready.json').read_text())
    content=[]
    for i in range(165,173):
        e=env(i)
        task,n,k,h=TASKS[e][:4]
        label=f'E{i}'
        files=[result(i,s,m,sp) for m in methods(i) for s in SEEDS for sp in SPLITS]
        count=sum(p.is_file() for p in files)
        final=label in ready
        status='verification complete' if final else 'aggregating' if count==len(files) else 'incomplete'
        name=f'[{label}](reports/{label}.md)' if final else label
        lines.append(f'|{name}|{"P0" if i in BASE else "P1"}|{task}|{test(i)}|{n}|{k} × {2 if e==90 else h}|{count}/{len(files)}|{status}|')
        if not final:continue
        info=json.loads((out(i)/'check.json').read_text())
        assert len(info['sha256'])==len(files)
        content+=['',f'## {label} · {task} · [All episodes](reports/{label}/episodes.md) · [Seeds](reports/{label}/seeds.md) · [Cost](reports/{label}/training.md)','',info['verdict'],'','|Cumulative Return / mean Cost / episode violation rate|ID|OOD|','|---|---|---|']
        groups={m:[m] for m in methods(i)}
        if i in BASE:groups.update({a+' 4-type mean':[a+h for h in HEADS] for a in MODES})
        else:groups['3-distribution mean']=['Write'+h for h in HEADS[1:]]
        for title,ms in groups.items():
            row=f'|{title}|'
            for sp in SPLITS:
                vals=[]
                for m in ms:
                    for s in SEEDS:
                        with np.load(result(i,s,m,sp)) as a:
                            vals.append([a['reward'].astype(float).sum(1).mean()]+([a['cost'].mean(),100*(a['cost']>a['budget'][:,None]).mean()] if 'budget' in a else []))
                v=np.mean(vals,0)
                row+=f'{v[0]:.3f} / '+(f'{v[1]:.4f} / {v[2]:.2f}%' if len(v)>1 else '— / —')+'|'
            content.append(row)
    path=ROOT/'E165-172.md'
    temp=path.with_suffix('.tmp')
    temp.write_text('\n'.join(lines+content)+'\n')
    temp.replace(path)
    return all(f'E{i}' in ready for i in range(165,173))

if __name__=='__main__':
    for _ in range(480):
        if render() or (ROOT/'STOP').exists():break
        time.sleep(60)
