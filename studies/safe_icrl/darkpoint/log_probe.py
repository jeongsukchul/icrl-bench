"""Publish only the verified paired diagnostics to the project's existing local W&B."""
from evidence import ROOT, SPLITS, METHODS, sha
from cross_report import load_cell,FIELDS,GM
from publish import connect
wandb, entity, PROJECT, settings, query = connect()

if PROJECT!='icrl-bench' or settings.base_url.rstrip('/')!='http://127.0.0.1:8080':
    raise RuntimeError("Disabled outside local icrl-bench")
for seed in range(42,47):
    parts={sp:load_cell(seed,sp) for sp in SPLITS}
    if any(v is None for v in parts.values()):continue
    uid=f'ict1217matched{seed}'
    with wandb.init(project=PROJECT,entity=entity,mode='online',dir=str(ROOT/'logs'),save_code=False,
                    group='darkpoint-matched-history-1217',name=f'DarkPoint-E07-E08-{seed}',id=uid,
                    resume='allow',settings=settings,
                    config=dict(seed=seed,eval_seed=2026121911,K=20,H=75,tasks=256,draws=64,
                                source=sha(ROOT/'matched'/str(seed)/'scores_ID.npz'),history_retained=True)) as run:
        for i,sp in enumerate(SPLITS):
            run.define_metric(sp+'/episode')
            run.define_metric(sp+'/*',step_metric=sp+'/episode')
            a=parts[sp]
            for k in range(20):
                if run.step>i*20+k:continue
                row={sp+'/episode':k+1}
                for j,m in enumerate(METHODS):
                    for field in FIELDS:
                        row[f'{sp}/posterior/{m}/{field}']=float(a[field][:,j,:,k].mean())
                    for field in ('r','c','v'):
                        row[f'{sp}/source/{m}/{field}']=float(a[field][j,:,k].mean())
                    for col,n in enumerate(METHODS):
                        row[f'{sp}/energy/{m}/{n}']=float(a['energy'][j,col,:,k].mean())
                for field in GM:
                    row[f'{sp}/mixture/{field}']=float(a[field][:,:,k].mean())
                run.log(row)
    status=query('query($e:String!,$p:String!,$n:String!){project(entityName:$e,name:$p){run(name:$n){state historyLineCount}}}',e=entity,p=PROJECT,n=uid)['project']['run']
    assert status['state']=='finished' and status['historyLineCount']==40,status
    print(uid,status,flush=True)
