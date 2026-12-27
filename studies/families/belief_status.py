"""Read-only snapshot of trained models, paired evaluations and verification."""
import time,json
from datetime import datetime
from zoneinfo import ZoneInfo
from belief_specs import SPECS,SEEDS,fits,methods,base,raw
from common import ROOT,SPLITS
from results import LINK,rid

def status():
    now=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%F %T KST')
    lines=['# Student와 belief 학습 현황','',now,'',
      '분할별 ID·OOD 원자료가 모두 저장된 정책을 평가 완료로 센다. 과제별 검산은 별도다.',
      f'[로컬 W&B]({LINK})에서 config.experiment_id로 필터하고 job_type을 train 또는 eval로 고른 후 config.method로 묶는다. train/updates 대비 train/loss와 ID·OOD 각각 episode 대비 cumulative_return을 확인한다. E59는 mean_cost, cumulative_violation을 함께 확인한다.',
      '','|과제|Student 저장|추정기 저장|양쪽 평가|W&B 검산|보고서|','|---|---:|---:|---:|---:|---|']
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
        dest=f'[{e}](reports/{e}.md)' if ready else f'[설계](reports/{e}/registered.md)'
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
