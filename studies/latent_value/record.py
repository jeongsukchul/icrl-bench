"""Publish to local W&B only via the established readback-verified client."""
import csv,sys,hashlib,json
from paths import D,ROOT,SEEDS,ES,sha,read
sys.path.insert(0,str(D))
import publish as wb
wb.ROOT=ROOT
wb.DEST=ROOT/'reports/wandb'
wb.DEST.mkdir(exist_ok=True)
CFG={'E09':('DarkPoint',20,75,256,'direction','original'),
     'E17':('Alchemy',10,2,1536,'selector','reward25'),
     'E18':('DarkPoint',20,75,256,'prefix_and_tail','GG'),
     'E10':('DarkPoint',20,75,256,'intervention','resample')}

def runid(e,m,s):return f'lv1218{e.lower()}{m.replace("_","")}s{s}'
def jobs(e):
    report=ROOT/'reports'/e
    assert sha(report/'curves.csv')==read(report/'verified.json')['curves']
    with (report/'curves.csv').open() as f: lines=list(csv.DictReader(f))
    env,k,h,n,variable,base=CFG[e]
    for m in dict.fromkeys(v['method'] for v in lines):
        for s in SEEDS[e]:
            rows={}
            for r in lines:
                if r['seed']!=str(s) or r['method']!=m:continue
                t=int(r['k']); p=r['split']+'/'
                row=rows.setdefault(t,{})
                row[p+'episode']=t
                row.update({p+key:float(v) for key,v in r.items() if key not in ('seed','k','method','split')})
            rows=[rows[t] for t in sorted(rows)]
            assert len(rows)==(5 if e=='E09' else k) and all('ID/episode' in row and 'OOD/episode' in row for row in rows)
            cfg=dict(experiment_id=e,research_topic='Latent information and decision value',environment=env,method=m,
                     seed=s,attempt=1,comparison_suite=e+'-latent-1218',baseline=base,comparison_variable=variable,
                     teacher='Axis' if e=='E17' else m.split('_')[0] if e=='E10' else 'goal',
                     estimator='Gaussian and FM' if e in ('E17','E18') else 'Gaussian' if e=='E10' else m.split('_')[0],
                     training_budget=0,eval_seed=ES[e],evaluation_protocol=f'K{k} H{h} n={n} per split, retained history',
                     data_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,allow_nan=False).encode()).hexdigest())
            if e=='E18':
                names = {'G':'Gaussian','F':'FM'}
                cfg.update(prefix=names[m[0]],tail=names[m[1]],switch_after=5,nfe=16,
                           per_episode_samples=1,checkpoints='E05')
            yield dict(name=f'{e} · {m} · s{s}',group=f'{e} · {env} {variable}',id=runid(e,m,s),config=cfg,
                       tags=['latent-value','icrl-comparison',e,env,m],job_type='eval' if e in ('E10','E18') else 'diagnostic'),rows

if __name__=='__main__':
    exp,idx,n=sys.argv[1:]
    client=wb.connect()
    client[0].require('core')
    for j,(meta,rows) in enumerate(jobs(exp)):
        if j%int(n)==int(idx):wb.publish(client,meta,rows)
