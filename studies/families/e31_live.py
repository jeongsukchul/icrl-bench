"""Mirror committed E31 epochs to the local server, once per fit."""
import fcntl
import json
import sys
import time
from common import ROOT,note
from train_log import committed,wb


def stream(seed,kind,method):
    label={'gaussian':'G','fm':'F'}[method]+{'cosine':'Align','infonce':'NCE'}[kind]
    d=ROOT/'models'/f'E31-{seed}'/kind/'models'/method
    rid=f'fam1218e31train{label.lower()}s{seed}'
    lock=(ROOT/'logs'/f'{rid}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=time.monotonic()
    while not (d/'config.json').exists():
        if (ROOT/'STOP').exists() or time.monotonic()-start>5400:raise SystemExit(8)
        time.sleep(6)
    align=json.loads((d/'config.json').read_text())['history_alignment']
    cfg=dict(experiment_id='E31',comparison_suite='family-1218-E31',task='DarkPoint',seed=seed,
             method=label,baseline=label[0]+'Base',stage=method,target='full18/1.5',dim=18,
             teacher='fixed PPO-Lag',archive='E05 shared',trials=648,history_alignment=align,
             training_samples=8014774,history='4x64 Transformer',nfe=16,attempt=1)
    wandb,entity,project,settings,query=wb.connect()
    with wandb.init(project=project,entity=entity,settings=settings,job_type='train',dir=str(ROOT/'logs'),
                    name=f'E31 · train {label} · s{seed}',id=rid,group='E31 · DarkPoint Alignment',mode='online',
                    resume='allow',save_code=False,tags=['E31','DarkPoint','family-1218','training',label],config=cfg) as run:
        axis=method+'/epoch'
        run.define_metric(axis)
        run.define_metric(method+'/*',step_metric=axis)
        seen=run.step
        last=time.monotonic()
        note('training',run.url,'starting at',seen)
        while True:
            if (ROOT/'STOP').exists():raise SystemExit(8)
            done=(d/'fit.json').exists()
            rows=committed(d,method)
            if len(rows)>seen:
                for i in range(seen,len(rows)):run.log(rows[i],step=i)
                seen=len(rows)
                last=time.monotonic()
                note(seed,method,'synced',seen,'rows')
            if done:
                assert seen==len(rows) and seen>0
                break
            if time.monotonic()-last>3600:raise RuntimeError('No new records for 1h')
            time.sleep(6)
    for _ in range(15):
        resp=query(wb.QUERY,e=entity,p=project,n=rid)['project']['run']
        if resp and resp['state']=='finished' and resp['historyLineCount']==seen:break
        time.sleep(2)
    assert resp and resp['state']=='finished' and resp['historyLineCount']==seen
    note(seed,method,resp['state'],resp['historyLineCount'])

if __name__=='__main__':stream(int(sys.argv[1]),*sys.argv[2:])
