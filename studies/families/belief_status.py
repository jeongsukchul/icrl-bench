"""Read-only snapshot of trained models, paired evaluations and verification."""
import time,json
from datetime import datetime
from zoneinfo import ZoneInfo
from belief_specs import SPECS,SEEDS,fits,methods,base,raw
from common import ROOT,SPLITS
from results import LINK,rid

def status():
    now=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%F %T KST')
    lines=['# Student and belief training status','',now,'',
      'A policy counts as evaluation complete when the raw ID·OOD data of each split are all saved. Per-task checks are separate.',
      f'In [local W&B]({LINK}), filter by config.experiment_id, choose train or eval as job_type, then group by config.method. Check train/loss against train/updates and cumulative_return against episode for each of ID·OOD. For E59 also check mean_cost and cumulative_violation.',
      '','|Task|Students saved|Estimators saved|Both evaluations|W&B check|Report|','|---|---:|---:|---:|---:|---|']
    links=[]
    done=True
    for e,(name,*_) in SPECS.items():
        all_m=methods(e)
        nf=len(fits(e))*len(SEEDS)
        npol=len(all_m)*3
        pol=sum((base(e,s)/(m+'.json')).is_file() for s in SEEDS for m in all_m)
        fit=sum((base(e,s)/(m+'.json')).is_file() for s in SEEDS for m in fits(e))
        ev=sum(all(raw(e,s,m,p).is_file() for p in SPLITS) for s in SEEDS for m in all_m)
        receipts=list((ROOT/'reports/wandb').glob('fam1218'+e.lower()+'*.json'))
        ready=(ROOT/'reports'/f'{e}.md').is_file()
        done=done and ready and len(receipts)==2*npol+nf
        dest=f'[{e}](reports/{e}.md)' if ready else f'[design](reports/{e}/registered.md)'
        lines.append(f'|{e} {name}|{pol}/{npol}|{fit}/{nf}|{ev}/{npol}|{len(receipts)}/{2*npol+nf}|{dest}|')
        links.extend(['',f'## {e} · {name}',''])
        for m in fits(e)+all_m:
            marks=[]
            for s in SEEDS:
                for j in ('train','eval'):
                    key=rid(e,j+m,s)
                    if (ROOT/f'reports/wandb/{key}.json').exists():marks.append(f'[s{s} {j}]({LINK}/runs/{key})')
            if marks:links.append('- '+m+' '+' · '.join(marks))
    tmp=ROOT/'BELIEF_STATUS.tmp'
    tmp.write_text('\n'.join(lines+links)+'\n')
    tmp.replace(ROOT/'BELIEF_STATUS.md')
    return done
if __name__=='__main__':
    while not status():time.sleep(30)
