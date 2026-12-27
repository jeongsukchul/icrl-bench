"""E04 live training mirror. Validation during training stays separate from final evaluation."""
import fcntl
import json
import sys
import time

from catalog import ROOT, require, spec
from publish import DEST, connect, readback


def metadata(arm,seed,cfg):
    require(cfg['seed']==seed and cfg['latent_input']=='gaussian_'+arm and cfg['utd']==64 and
            cfg['total_transitions']==30000000 and cfg['eval_seed']==2026121001 and cfg['eval_worlds']==32,arm)
    run=spec('E04',arm,'Student '+arm.title(),seed,'train',arm.title(),'Gaussian',
             suite='DP-E04-training-1001',utd=64,hold='sample8',total_transitions=30000000)
    run['config'].update(eval_seed=cfg['eval_seed'],tasks=cfg['eval_worlds'],data_sha256=cfg['archive_sha256'],
                         teacher_sha256=cfg['teacher_sha256'],adapter_sha256=cfg['adapter_sha256'])
    return run


def events(path):
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b'\n'):continue
        e=json.loads(line)
        if e['stage']=='training':
            yield {'train/'+k:e[k] for k in ('steps','updates','actor_loss','critic_loss','total_interactions',
                    'lambda_value','sampled_transitions','grad_norm','utd','learning_rate','seconds')}
        if e['stage']=='evaluation' and e['cohort'] in ('ID','OOD'):
            yield {'validation_'+e['cohort']+'/'+k:v for k,v in dict(steps=e['step'],
                cumulative_return=e['trial_return'],mean_cost=e['cost'],cumulative_violation=100*e['violation']).items()}


def stream(arm,seed):
    folder=ROOT/'bw/training'/f'{arm}_s{seed}'
    cfgfile=folder/'config.json'
    raw=folder/'metrics.jsonl'
    marker=DEST/f'{arm}{seed}.training'
    stop=DEST/'STOP'
    for _ in range(2880):
        if marker.exists() or stop.exists():return
        if cfgfile.is_file() and raw.is_file():break
        time.sleep(30)
    else:raise TimeoutError(folder)
    meta=metadata(arm,seed,json.loads(cfgfile.read_text()))
    client=connect()
    wandb,entity,project,settings,_=client
    with wandb.init(project=project,entity=entity,mode='online',dir=str(ROOT/'logs'),save_code=False,
                    settings=settings,resume='allow',**meta) as run:
        for group,axis in [('train','total_interactions'),('validation_ID','steps'),('validation_OOD','steps')]:
            run.define_metric(group+'/'+axis)
            run.define_metric(group+'/*',step_metric=group+'/'+axis)
        cursor=run.step
        for _ in range(4320):
            if stop.exists():return
            complete=folder/'complete.json'
            rows=list(events(raw))
            for row in rows[cursor:]:
                run.log(row)
                cursor+=1
            if complete.exists():
                end=json.loads(complete.read_text())
                if end['completed'] and any(r.get('train/steps')==end['steps'] for r in rows):break
            time.sleep(30)
        else:raise TimeoutError(folder)
    result=readback(client,meta)
    require(result['state']=='finished' and result['historyLineCount']==cursor,meta['id'])
    marker.write_text(meta['id'])


if __name__=='__main__':
    arm,seed=sys.argv[1],int(sys.argv[2])
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/f'{arm}{seed}.trainlock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stream(arm,seed)
