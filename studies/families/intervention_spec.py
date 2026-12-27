"""Frozen policy interventions and matched replay order. No accelerator imports."""
import json
from parity_spec import (REPO,ROOT,SEEDS,TASK,METHODS,check,digest,write,note,
                         raw,modeldir,out,splits,evaluation_seed,plan_for)
PLAN_I=REPO/'research/protocols/20261221_sampling_and_order.md'
BASE=dict(zip(range(196,202),(177,178,189)*2))
P0=tuple(list(BASE)[:3])
P1=tuple(list(BASE)[3:])
MODES=('Mean','Global','Shuffle','Fixed')
REPLAY=('FixedFull','Replay','Curriculum','Shuffled')
def arms(i):
    return tuple(m+c for m in ('Gaussian','FM') for c in MODES) if i in P0 else REPLAY
def source(i,m):
    return 195 if i==196 and m in METHODS[2:] else BASE[i]
def guard(i):
    check(BASE[i])
    if i==196:check(195)
    d=out(i)
    assert digest(PLAN_I)==digest(d/'registered.md')==json.loads((d/'manifest.json').read_text())['protocol']
def label(i):
    return TASK[BASE[i]][0]+(' P0 sampling' if i in P0 else ' P1 replay order')
def register():
    assert all(not out(i).exists() for i in BASE)
    for i,e in BASE.items():
        task,n,k,h,b,t,margin=TASK[e]
        d=out(i)
        d.mkdir()
        (d/'registered.md').write_bytes(PLAN_I.read_bytes())
        for s in SEEDS:modeldir(i,s).mkdir(parents=True)
        write(d/'manifest.json',experiment_id=f'E{i}',comparison_suite=label(i),
              comparison_variable='latent sampling' if i in P0 else 'exposure order',
              baseline='GaussianShuffle' if i in P0 else 'Shuffled',task=task,
              eval_seed=evaluation_seed(e),trials_per_split=n,K=k,H=h,seeds=SEEDS,
              methods=arms(i),references={m:source(i,m) for m in METHODS},attempt=1,
              updates=0 if i in P0 else 4000,batch_size=64,labels=k*b*t,threshold=margin,
              splits=splits(e),expected_split_files=len(arms(i))*3*len(splits(e)),
              protocol=digest(PLAN_I),tags=['paired-eval',task,'frozen-sampling' if i in P0 else 'order-control'],
              trigger='intervention_report.py validates every seed and split',
              template='verdict, paired contrasts, ID/OOD curves, sources, training, seeds and local W&B')
        with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as f:
            f.write(f'\n- E{i} · {label(i)} · [Design](protocols/{PLAN_I.name}) · [Registration](../runs/track_a_1215/families_1218/reports/E{i}/manifest.json) · 42–44 · evaluation {evaluation_seed(e)} · K{k} H{h}\n')
        guard(i)
if __name__=='__main__':register()
