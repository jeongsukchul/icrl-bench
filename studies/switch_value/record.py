"""Upload validated episode histories to the project's local W&B service only."""
import json,sys,csv,hashlib
from common import REPO,ROOT,SEEDS,METHODS,SC,INFO_METHODS
sys.path.insert(0,str(REPO/'studies/safe_icrl/darkpoint'))
import publish as mirror
mirror.ROOT=ROOT
mirror.DEST=ROOT/'reports/wandb'
mirror.DEST.mkdir(exist_ok=True)

def runid(exp,method,seed):
    return f'switch1217{exp.lower()}{method}s{seed}'+('a2' if exp=='E13' else '')

def run(exp,i,n):
    folder=ROOT/'reports'/exp
    check=json.loads((folder/'verified.json').read_text())
    with (folder/'curves.csv').open() as f:
        curves=list(csv.DictReader(f))
    env,k,h,count,es=SC[exp]
    client=mirror.connect()
    client[0].require('core')
    for task,(seed,method) in enumerate((s,m) for s in SEEDS for m in (INFO_METHODS if exp=="E16" else METHODS)):
        if task%n!=i:
            continue
        rows=[{} for _ in range(k)]
        for r in curves:
            if r['method']!=method or r['seed']!=str(seed):
                continue
            prefix=r['split']+'/'
            row=rows[int(r['k'])-1]
            row[prefix+'episode']=int(r['k'])
            row.update({prefix+name:float(val) for name,val in r.items()
                   if name not in ['seed','method','split','k'] and val!='NA'})
        assert all('ID/cumulative_return' in r and 'OOD/cumulative_return' in r for r in rows)
        cfg=dict(experiment_id=exp,environment=env,method=method,seed=seed,attempt=2 if exp=='E13' else 1,
             research_topic='Selective one-time intervention',comparison_suite=exp+'-switch-1217',
             comparison_variable='gate',baseline='reward25' if exp=='E16' else 'fail25',teacher='frozen policies',
             estimator='known transition model' if exp=='E16' else 'public history',training_budget=0,selector_pairs=0 if exp=='E16' else count,
             eval_seed=es,dev_seed=None if exp=='E16' else es-100,cost_defined=(exp=='E13'),
             evaluation_protocol=f'K{k} H{h} n={count} per split, retained history, episode 6',
             data_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,allow_nan=False).encode()).hexdigest())
        meta=dict(name=f'{exp} · {method} · s{seed}',group=f'{exp} · {env} switch value',id=runid(exp,method,seed),
                  config=cfg,job_type='diagnostic',tags=['icrl-comparison','switch-value',exp,env,method])
        mirror.publish(client,meta,rows)
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
