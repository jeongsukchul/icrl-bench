"""One eval run per policy seed and executed branch, local service only."""
import hashlib,json,sys
from settings import *
from tables import read_rows
sys.path.insert(0,str(D))
import publish as wb
wb.ROOT=ROOT
wb.DEST=ROOT/'reports/wandb'
LINK=wb.PROJECT_URL
SUITE='DP-action-1218'

def jobs():
    integrity()
    assert read(REPORT/'independent.json')['checked']
    for name,digest in read(REPORT/'verified.json')['tables'].items():
        assert digest==sha(REPORT/name)
    curves=read_rows(REPORT/'curves.csv')
    checks=read_rows(REPORT/'checks.csv')
    details=read_rows(REPORT/'discovery.csv')
    for method in METHODS:
        for s in SEEDS:
            stream={}
            def relevant(r):
                return r['method']==method and r['seed']==str(s)
            for r in filter(relevant,curves):
                k=int(r['k'])
                row=stream.setdefault(k,{})
                sp=r['split']+'/'
                row[sp+'episode']=k
                for field,v in list(r.items())[4:]:
                    row[sp+('return' if field=='reward' else field)]=float(v)
            rows=[stream[k] for k in range(1,21)]
            for source in (checks,details):
                for r in filter(relevant,source):
                    for key,val in list(r.items())[3:]:
                        rows[-1][r['split']+'/'+key]=float(val)
            assert len(stream)==20 and all('ID/episode' in r and 'OOD/episode' in r for r in rows)
            cfg=dict(experiment_id='E22',research_topic='DarkPoint action dispersion',method=method,
                     comparison_suite=SUITE,comparison_variable='first_action_variance',baseline='ActionG',
                     environment='DarkPoint',seed=s,attempt=1,eval_seed=EVAL,training_budget=0,
                     teacher='goal',estimator={'GG':'Gaussian','GateFM':'FM'}.get(method,'Gaussian with FM calibration'),
                     checkpoint='E05',K=20,H=75,history_retained=True,tasks=512,
                     prefix='Gaussian',nfe=16,cut=5,derived=False,pilot=256,audit=256,
                     evaluation_protocol='shared new tasks, episode budget reset, history carried, switch at k6 if missed',
                     data_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,allow_nan=False).encode()).hexdigest())
            meta=dict(name=f'E22 · {method} · s{s}',group='E22 · First action variance',
                      id=f'act1218e22{method.lower()}s{s}',config=cfg,
                      tags=['action-match','icrl-comparison','E22','DarkPoint',method],job_type='eval')
            yield meta,rows

if __name__=='__main__':
    client=wb.connect()
    client[0].require('core')
    for j,job in enumerate(jobs()):
        if j%int(sys.argv[2])==int(sys.argv[1]):wb.publish(client,*job)
