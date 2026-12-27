"""Stream recorded metrics for one independently scheduled E29 training stage."""
import fcntl,sys,time
from pathlib import Path
from common import ROOT,note
from train_log import committed,wb

def stream(seed,stage):
    home=ROOT/'models'/f'E29-{seed}'
    d=home/'teacher' if stage=='teacher' else home/'models'/stage
    rid=f'fam1218e29{stage}s{seed}'
    lock=(ROOT/'logs'/f'{rid}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=time.monotonic()
    while not (d/'config.json').exists():
        if (ROOT/'STOP').exists() or time.monotonic()-start>21600:raise SystemExit(8)
        time.sleep(10)
    cfg=dict(experiment_id='E29',comparison_suite='family-1218-E29',task='DarkPoint',seed=seed,
             stage=stage,context_mode='raw',target='goal_xy/1.5',dim=2,context_encoder=False,
             teacher='PPO-Lag',teacher_cap=2000000,archive='E05 shared',trials=648,
             training_samples=8014774,history='4x64 Transformer',nfe=16,attempt=1)
    wandb,entity,project,settings,query=wb.connect()
    with wandb.init(project=project,entity=entity,settings=settings,job_type='train',dir=str(ROOT/'logs'),
                    name=f'E29 · XY {stage} · s{seed}',id=rid,group='E29 · DarkPoint XY',mode='online',
                    resume='allow',save_code=False,tags=['E29','DarkPoint','family-1218','training',stage],config=cfg) as run:
        axis=stage+('/steps' if stage=='teacher' else '/epoch')
        run.define_metric(axis);run.define_metric(stage+'/*',step_metric=axis)
        seen=run.step;last=time.monotonic()
        note('training',run.url,'starting at',seen)
        while True:
            if (ROOT/'STOP').exists():raise SystemExit(8)
            done=(d/'fit.json').exists()
            rows=committed(d,stage)
            if len(rows)>seen:
                for i in range(seen,len(rows)):run.log(rows[i],step=i)
                seen=len(rows);last=time.monotonic()
                note(seed,stage,'synced',seen,'rows')
            if done:break
            if time.monotonic()-last>3600:raise RuntimeError('No new records for 1h')
            time.sleep(12)
    for _ in range(10):
        resp=query(wb.QUERY,e=entity,p=project,n=rid)['project']['run']
        if resp and resp['state']=='finished' and resp['historyLineCount']==seen:break
        time.sleep(2)
    note(seed,stage,resp['state'],resp['historyLineCount'])
if __name__=='__main__':stream(int(sys.argv[1]),sys.argv[2])
