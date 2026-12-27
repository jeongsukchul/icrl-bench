"""Read-only numerical synopsis of completed P0/P1 studies. No selection over seeds."""
import json,time
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from evidence_spec import *

def render():
    when=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%m-%d %H:%M KST')
    lines=['# P0·P1 공개 기억 비교','',f'{when} 집계. 각 과제의 두 단계는 평가 시드가 다르다. 시드 42–44. 회차 간 이력 유지, 매회 예산 복원. Alchemy는 두 동작 중 한 번만 선택한다. 분할별 과제 수 표기.','',
           '[사전등록](../../../research/protocols/20261221_evidence_access.md) · [로컬 W&B](http://127.0.0.1:8080/sukchul/icrl-bench). experiment_id로 필터 후 method로 그룹화. 결과는 검산된 행만 표시한다.','',
           '|번호|절차|과제|평가|수|K × H|저장 파일|상태|','|---|---|---|---|---|---|---|---|']
    ready=json.loads((ROOT/'ready.json').read_text())
    content=[]
    for i in range(165,173):
        e=env(i)
        task,n,k,h=TASKS[e][:4]
        label=f'E{i}'
        files=[result(i,s,m,sp) for m in methods(i) for s in SEEDS for sp in SPLITS]
        count=sum(p.is_file() for p in files)
        final=label in ready
        status='검산 완료' if final else '집계 중' if count==len(files) else '미완료'
        name=f'[{label}](reports/{label}.md)' if final else label
        lines.append(f'|{name}|{"P0" if i in BASE else "P1"}|{task}|{test(i)}|{n}|{k} × {2 if e==90 else h}|{count}/{len(files)}|{status}|')
        if not final:continue
        info=json.loads((out(i)/'check.json').read_text())
        assert len(info['sha256'])==len(files)
        content+=['',f'## {label} · {task} · [전 회차](reports/{label}/episodes.md) · [시드](reports/{label}/seeds.md) · [비용](reports/{label}/training.md)','',info['verdict'],'','|누적 Return / 평균 Cost / 회차 위반율|ID|OOD|','|---|---|---|']
        groups={m:[m] for m in methods(i)}
        if i in BASE:groups.update({a+' 4종 평균':[a+h for h in HEADS] for a in MODES})
        else:groups['3종 분포 평균']=['Write'+h for h in HEADS[1:]]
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
