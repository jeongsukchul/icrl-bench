"""Immutable matched-label study inventory."""
from prefix_spec import REPO,ROOT,out,modeldir,digest,raw,SEEDS,write,note
import json
PLAN=REPO/'research/protocols/20261221_parity.md'
METHODS=('DPT','ASTEROID','Point','Gaussian','GMM4','FM')
REACH=dict(zip(range(180,189),(2,3,4,5,10,2,4,5,10)))
# task, eval N, K, H, tasks/stage, labels/task, minimum effect
TASK={
    177:('SymbolicAlchemy',128,10,20,64,20,5),
    178:('DarkPoint',256,20,75,64,1,.5),
    179:('DarkPointCorners',256,20,75,64,1,.5),
    **{e:(f'Reacher{n}',128,3,n*100 if e<185 else 300,128,8,1) for e,n in REACH.items()},
    189:('HiddenRoute',256,20,75,64,1,.5),
    190:('MetaFrozenLake',64,10,36,64,1,.3),
    191:('XLand',128,20,243,64,1,.2),
    192:('Room40',320,40,400,16,8,160),
    193:('Push',50,10,500,16,8,500),
    194:('Navigation',20,40,20,16,8,4)}
REPLAY_PLAN=REPO/'research/protocols/20261221_asteroid_replay.md'
LAKE_PLAN=REPO/'research/protocols/20261221_lake_replay.md'
def plan_for(i):
    if i==210:return LAKE_PLAN
    return REPLAY_PLAN if i==195 else PLAN
def evaluation_seed(i):return 2026124177 if i==195 else 2026124190 if i==210 else 2026124000+i
def methods(i):
    if i in (195,210):return METHODS[2:]
    return METHODS+(('DPTAux','FMReplay') if i==177 else ())
def splits(i):
    return ('ID','OOD')+{189:('Gain','Start'),190:('Slip','Map'),210:('Slip','Map'),191:('Three',)}.get(i,())
def check(i):
    for root in [REPO,ROOT,ROOT.parent,ROOT.parent/'transfer_interventions_1217']:
        if any((root/x).exists() for x in ('STOP','PAUSE')):raise SystemExit(8)
    assert digest(plan_for(i))==digest(out(i)/'registered.md')==json.loads((out(i)/'manifest.json').read_text())['protocol']
def register():
    for e,(task,n,k,h,b,t,margin) in TASK.items():
        d=out(e)
        d.mkdir(exist_ok=False)
        (d/'registered.md').write_bytes(PLAN.read_bytes())
        write(d/'manifest.json',experiment_id=f'E{e}',comparison_suite='Parity-E'+str(e),comparison_variable='method',baseline='DPT',
              task=task,eval_seed=2026124000+e,trials_per_split=n,K=k,H=h,seeds=SEEDS,methods=methods(e),attempt=1,
              updates=4000,batch_size=64,labels=k*b*t,threshold=margin,splits=splits(e),expected_split_files=len(methods(e))*3*len(splits(e)),
              protocol=digest(PLAN),tags=['paired-eval','matched-labels',task],trigger='parity_finish.py after validation of all seed-method pairs',
              template='decision, paired contrasts, full curves, per seed, supervision, W&B')
        for s in SEEDS:modeldir(e,s).mkdir(parents=True,exist_ok=True)
        with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as f:
            f.write(f'\n- E{e} {task} K{k} H{h} · [design](protocols/{PLAN.name}) · [registration](../runs/track_a_1215/families_1218/reports/E{e}/manifest.json) · {2026124000+e} · 42–44 · {k*b*t} labels\n')
if __name__=='__main__':register()
TASK[195]=TASK[177]
TASK[210]=TASK[190]
