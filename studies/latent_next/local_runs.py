"""Upload one run per seed and method to the project's readback-verified local W&B."""
import hashlib,json,sys
from config_next import ROOT, D, sha, read, EVAL, SEEDS
from tables import read_rows
sys.path.insert(0,str(D))
import publish as wb
wb.ROOT=ROOT
wb.DEST=ROOT/'reports/wandb'
LINK='http://127.0.0.1:8080/sukchul/icrl-bench'
SUITE='DP-latent-next-1218'

def jobs(exp):
    folder=ROOT/'reports'/exp
    assert sha(folder/'curves.csv')==read(folder/'verified.json')['tables']['curves.csv']
    probe=exp=='E19'
    variable='probe_inputs' if probe else 'discovery_switch'
    curves=read_rows(folder/'curves.csv')
    scores=read_rows(folder/'checks.csv')
    for method in dict.fromkeys(r['method'] for r in curves):
        for s in SEEDS[exp]:
            stream={}
            for r in curves:
                if r['method']!=method or r['seed']!=str(s):continue
                k=int(r['k'])
                row=stream.setdefault(k,{})
                sp=r['split']+'/'
                row[sp+'episode']=k
                for field,v in list(r.items())[4:]:
                    row[sp+('return' if field=='reward' else field)]=float(v)
            rows=[stream[k] for k in range(1,21)]
            if probe:
                tag,m=method.split('_',1)
                for rec in scores:
                    if (rec['student'],rec['probe'],rec['seed'])==(tag,m,str(s)):
                        for field in ('goal_mse','constant_mse','direction_mse','code_mse','test_tasks'):
                            rows[-1][rec['split']+'/prehit_k2_5_'+field]=float(rec[field])
            assert len(stream)==20 and all('ID/episode' in r and 'OOD/episode' in r for r in rows)
            cfg=dict(experiment_id=exp,research_topic='DarkPoint discovery and latent use',method=method,
                     comparison_suite=SUITE,comparison_variable=variable,baseline=tag+'_h' if probe else 'RandomRate',
                     environment='DarkPoint',seed=s,attempt=1,eval_seed=EVAL[exp],training_budget=0,
                     teacher=tag if probe else 'goal',estimator='Gaussian' if probe else 'Gaussian and FM',
                     checkpoint='E04' if probe else 'E05',K=20,H=75,history_retained=True,tasks=256 if probe else 512,
                     evaluation_protocol='K=20 H=75, same tasks per split, episode budget reset, retained history',
                     data_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,allow_nan=False).encode()).hexdigest())
            if probe:cfg.update(probe=m,reference_policy=tag,baseline='h',policy_curves_shared=True)
            else:cfg.update(prefix='Gaussian',nfe=16,cut=5,derived=method not in ('GG','GF','SpreadG'))
            rid=f'ln1218{exp.lower()}{method.replace("_","").lower()}s{s}'
            meta=dict(name=f'{exp} · {method} · s{s}',group=f'{exp} · {variable}',id=rid,config=cfg,
                      tags=['latent-next','icrl-comparison',exp,'DarkPoint',method],job_type='diagnostic' if probe else 'eval')
            yield meta,rows

if __name__=='__main__':
    exp,i,n=sys.argv[1:]
    client=wb.connect()
    client[0].require('core')
    for j,job in enumerate(jobs(exp)):
        if j%int(n)==int(i):wb.publish(client,*job)
