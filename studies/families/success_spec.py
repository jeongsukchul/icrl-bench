"""E202–209. Public outcome memory and paired common-prefix evaluations."""
from parity_spec import (REPO,ROOT,SEEDS,TASK,METHODS,check,digest,write,note,raw,modeldir,out,evaluation_seed,plan_for)
import json

PLAN = REPO/'research/protocols/20261221_success_memory.md'
BASE = dict(zip(range(202,210),(178,189,178,189,178,189,179,177)))
SPLITS = ('ID','OOD')
FORK = (202,203)
DOSE = (204,205)
VALID = (208,209)
ABLATE = ('NoSuccess','NoFailure')
def seeds(i): return (52,53,54) if i in VALID else SEEDS
def es(i): return 2026124000+i if i in VALID else evaluation_seed(BASE[i])
def label(i):
    suite='P0 shared success' if i in FORK else 'P0 exposure' if i in DOSE else 'P2 verification' if i in VALID else 'P1 outcome memory'
    return TASK[BASE[i]][0]+' '+suite
def primary(i):
    return ('Point','Gaussian') if i in FORK else ('Post75','Post25') if i in DOSE else ('Memory','Replay')
def refs(i):
    if i in FORK or i in VALID:return {}
    e=BASE[i]
    return dict(DPT=e,ASTEROID=e,Replay=200 if e==178 else 201)
def names(i):
    if i in FORK:return METHODS
    if i in DOSE:return ('DPT','ASTEROID','Replay','Post25','Post75')
    return METHODS+('Replay','PlainMemory','Memory')+ABLATE
def jobs(i):return tuple(m for m in names(i) if m not in refs(i) and m not in ABLATE)
def products(m):return (m,*ABLATE) if m=='Memory' else (m,)
def source(i,m):return refs(i).get(m,i)
def origin(i,s):
    if i in VALID:return modeldir(i,s)
    return modeldir(200,s)/'recovered' if BASE[i]==178 else modeldir(189,s)
def guard(i):
    check(BASE[i])
    d=out(i)
    assert digest(PLAN)==digest(d/'registered.md')==json.loads((d/'manifest.json').read_text())['protocol']
def register():
    assert all(not out(i).exists() for i in BASE)
    for i,e in BASE.items():
        task,n,k,h,b,t,margin=TASK[e]
        d=out(i)
        d.mkdir()
        (d/'registered.md').write_bytes(PLAN.read_bytes())
        for s in seeds(i):modeldir(i,s).mkdir(parents=True)
        write(d/'manifest.json',experiment_id=f'E{i}',comparison_suite=label(i),comparison_variable=label(i).split(' ',2)[-1],
              primary=primary(i),baseline=primary(i)[1],task=task,eval_seed=es(i),trials_per_split=n,K=k,H=h,seeds=seeds(i),
              methods=names(i),references=refs(i),attempt=1,updates=0 if i in FORK else 4000,batch_size=64,labels=k*b*t,
              threshold=margin,splits=SPLITS,expected_split_files=(len(names(i))-len(refs(i)))*len(seeds(i))*2,
              protocol=digest(PLAN),tags=['paired-eval','success-memory',task],trigger='success_report.py validates all seed and split files',
              template='decision, paired contrasts, full curves, per seed, training and local W&B')
        with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as f:
            f.write(f'\n- E{i} {label(i)} · [Design](protocols/{PLAN.name}) · [Registration](../runs/track_a_1215/families_1218/reports/E{i}/manifest.json) · {seeds(i)} · evaluation {es(i)} · K{k} H{h}\n')
        guard(i)
if __name__=='__main__':register()
