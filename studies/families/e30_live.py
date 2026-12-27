"""Stream recorded metrics for one independently scheduled E30 training stage."""
import fcntl,sys,time
from pathlib import Path
from common import ROOT,note
from train_log import committed,wb

def stream(seed,stage):
    home=ROOT/'models'/f'E30-{seed}'
    label=stage
    zfit=label.startswith('z_')
    if zfit:home=home/'latent';stage=stage[2:]
    d=home/'teacher' if stage=='teacher' else home/'models'/stage
    rid=f'fam1218e30{label}s{seed}'
    lock=(ROOT/'logs'/f'{rid}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=time.monotonic()
    while not (d/'config.json').exists():
        if (ROOT/'STOP').exists() or time.monotonic()-start>21600:raise SystemExit(8)
        time.sleep(10)
    cfg=dict(experiment_id='E30',comparison_suite='family-1218-E30',task='DarkPoint',seed=seed,
             stage=label,context_mode='latent' if zfit else 'raw',target='E(c)' if zfit else 'full18/1.5',dim=32 if zfit else 18,context_encoder=zfit,
             teacher='PPO-Lag',teacher_cap=2000000,archive='E05 shared',trials=648,
             training_samples=8014774,history='4x64 Transformer',nfe=16,attempt=1)
    wandb,entity,project,settings,query=wb.connect()
    with wandb.init(project=project,entity=entity,settings=settings,job_type='train',dir=str(ROOT/'logs'),
                    name=f'E30 · Full18 {label} · s{seed}',id=rid,group='E30 · DarkPoint Full18',mode='online',
                    resume='allow',save_code=False,tags=['E30','DarkPoint','family-1218','training',label],config=cfg) as run:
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
