"""Mirror committed E25 training only. The evaluated episodes remain in separate runs."""
import fcntl, sys
from results import *
import publish as wb

def committed(d,stage):
    f=d/'metrics.jsonl'
    if not f.exists():return []
    prog=d/('status.json' if stage=='archive' else 'progress.json')
    if not prog.exists():return []
    summary=json.loads(prog.read_text())
    cutoff=summary.get('tasks' if stage=='archive' else ('round' if stage=='teacher' else 'epoch'),0)
    if stage=='archive':cutoff=1000000 if 'tasks' in summary or 'round' in summary else 0
    rows={}
    for line in f.read_text().splitlines(keepends=True):
        if not line.endswith('\n'):continue
        r=json.loads(line)
        if r['stage']=='learner_execution':continue
        idx=r.get('round',r.get('epoch'))
        if idx is None or idx>cutoff:continue
        rec={k:v for k,v in r.items() if isinstance(v,(int,float))}
        if stage=='teacher':
            for i,x in enumerate(r['multipliers']):rec['lambda_bin_'+str(i)]=x
            for name,x in zip(('total_loss','actor_loss','value_reward_loss','value_cost_loss','entropy','approx_kl','clip_rate'),r['loss']):rec[name]=x
        for key,v in (r.get('validation') or {}).items():
            if isinstance(v,(int,float)):rec['validation_'+key]=v
        if 'violation' in rec:rec['violation_pct']=100*rec.pop('violation')
        rows[idx]={stage+'/'+k:v for k,v in rec.items()}
    return [rows[k] for k in sorted(rows)]

def main(s):
    rid=f'fam1218e25trains{s}'
    folder=ROOT/'models'/f'E25-{s}'
    lock=(ROOT/'logs'/f'{rid}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    wandb,entity,project,settings,query=wb.connect()
    dirs=dict(teacher=folder/'teacher',archive=folder/'archive',
              gaussian=folder/'models/gaussian',fm=folder/'models/fm')
    cfg=dict(experiment_id='E25',comparison_suite='family-1218-E25',task='SafeCar',seed=s,
             teacher='PPO-Lag goal-only',teacher_transition_cap=2000000,archive_transition_cap=512000,
             adapter_epochs=8,teacher_K=1,archive_K=20,H=75,NFE=16,teacher_epochs=6,
             teacher_batch_size=512,adapter_batch_size=8,teacher_worlds=256,teacher_resumed_at_launch=(s==43))
    with wandb.init(project=project,entity=entity,settings=settings,job_type='train',dir=str(ROOT/'logs'),
                    name=f'E25 · SafeCar Training · s{s}',id=rid,group='E25 · SafeCar',
                    mode='online',resume='allow',save_code=False,tags=['E25','SafeCar','family-1218','training'],config=cfg) as run:
        for stage in dirs:
            axis=stage+('/steps' if stage in ('archive','teacher') else '/epoch')
            run.define_metric(axis);run.define_metric(stage+'/*',step_metric=axis)
        seen=run.step
        note('training',run.url,'starting at',seen)
        last=time.monotonic()
        while True:
            if (ROOT/'STOP').exists():raise SystemExit(8)
            done=all((d/'fit.json').exists() for d in dirs.values())
            rows=[r for stage,d in dirs.items() for r in committed(d,stage)]
            if len(rows)>seen:
                for i in range(seen,len(rows)):run.log(rows[i],step=i)
                seen=len(rows);last=time.monotonic()
                note(s,'synced',seen,'rows')
            if done:break
            if time.monotonic()-last>3600:raise RuntimeError('No new training records for 1h')
            time.sleep(15)
    response=query(wb.QUERY,e=entity,p=project,n=rid)['project']['run']
    note(s,response['state'],response['historyLineCount'])
if __name__=='__main__':main(int(sys.argv[1]))
