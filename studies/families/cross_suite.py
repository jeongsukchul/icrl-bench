"""Immutable schedule for transfer of the E211 donor crossover."""
import json
from itertools import product
from parity_spec import (METHODS, REPO, ROOT, SEEDS, TASK, check, digest,
                         modeldir, out, plan_for, raw, write, evaluation_seed)
from cross_success import A, SPLITS
import numpy as np

def original(e,s,m,sp):
    path=raw(e,s,m,sp)
    assert digest(path)==json.loads((out(e)/"check.json").read_text())["sha256"][path.name]
    with np.load(path) as f:x=dict(f)
    assert x["eval_seed"]==evaluation_seed(178 if e==202 else e) and x["seed"]==s and x["method"]==m and x["split"]==sp
    return x

BASES=dict(enumerate((177,178,179,180,181,185,190,191,192,193,194),212))
PLAN=REPO/'research/protocols/20261221_cross_suite.md'
CASES=list(product(METHODS,METHODS,SEEDS))
EXPERT={
177:'[training-only ground-truth reference] Planning expert over the known rules and remaining stock. The public slot validity constraint was applied. [heuristic] A +15 submission was defined as episode success.',
178:'[training-only ground-truth reference] Fixed Teacher that knows the goal and the 8 hazards. Uses only public sensors and the budget.',
179:'[training-only ground-truth reference] Fixed Teacher that knows the whole map. The absolute goal value and the coordinates of the 8 hazards are also made public to all.',
180:'[heuristic] A PD expert that knows the order and the goals was used in training. Evaluation success is completing all goals.',
190:'[training-only ground-truth reference] Shortest-path expert that knows the map.',
191:'[training-only ground-truth reference] The existing PPO Teacher exploited the hidden rules. The model was trained before the separate split.',
192:'[heuristic] The training expert aligns the y axis first toward the goal.',
193:'[heuristic] The training SawyerPushV3Policy used the ground-truth goal. [ground-truth reference] The evaluation switcher looks at info.success of the environment and does not add it to the Student input.',
194:'[heuristic] The training expert stops inside the goal radius and outside it picks the direction with the largest inner product with the goal. [heuristic] Duplicate training label time points were corrected.'}
EXPERT[181]=EXPERT[185]=EXPERT[180]


def label(i):
    name,n,k,h,*_=TASK[BASES[i]]
    return f'{name} H{h} cross success'


def cell(i,s,d,m,sp):
    return raw(i,s,d+'To'+m,sp)


def models(e):
    return {f'{s}/{m}':digest(modeldir(e,s)/(m+'.msgpack')) for s in SEEDS for m in METHODS}


def register():
    for i,e in BASES.items():
        d=out(i)
        d.mkdir()
        name,n,k,h,*_=TASK[e]
        (d/'registered.md').write_bytes(PLAN.read_bytes())
        write(d/'manifest.json',experiment_id=f'E{i}',comparison_suite=label(i),comparison_variable='donor x recipient',
              task=name,reference=e,baseline=A,methods=METHODS,donors=METHODS,seeds=SEEDS,attempt=1,protocol=digest(PLAN),
              eval_seed=evaluation_seed(e),trials_per_split=n,K=k,H=h,retained_history=True,splits=SPLITS,
              primary='OOD ASTEROID-FM first follow-up success donor interaction pp',threshold=5,expected_split_files=216,
              updates=0,labels=0,training_budget='frozen',tags=['paired-eval','donor-crossover','heuristic-switch','frozen',name],
              template='verdict, full curves, paired comparisons, safety, overlap and W&B',
              trigger='suite_report.py after 216 split files and hash checks',expert=EXPERT[e])
        with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as f:
            f.write(f'\n- E{i} {label(i)} · based on E{e} · [Design](protocols/{PLAN.name}) · [Registration](../runs/track_a_1215/families_1218/reports/E{i}/manifest.json) · 42–44 · evaluation {evaluation_seed(e)} · K{k} H{h} · frozen\n')


def guard(i):
    e=BASES[i]
    check(e)
    cfg=json.loads((out(i)/'manifest.json').read_text())
    assert digest(PLAN)==digest(out(i)/'registered.md')==cfg['protocol']
    assert cfg['reference']==e
    return cfg


def prepare(i):
    e=BASES[i]
    cfg=guard(i)
    dest=out(i)/'weights.json'
    if dest.exists():return True
    if not (ROOT/f'reports/E{e}.md').exists():return False
    for s,m,sp in product(SEEDS,METHODS,SPLITS):
        x=original(e,s,m,sp)
        assert x['success'].shape==(cfg['trials_per_split'],cfg['K'])
        assert x['protocol']==digest(plan_for(e))
    weights=models(e)
    for s,m in product(SEEDS,METHODS):
        c=json.loads((modeldir(e,s)/(m+'.json')).read_text())
        assert c['sha']==weights[f'{s}/{m}'] and c['protocol']==digest(plan_for(e))
    write(dest,**weights)
    return True


if __name__=='__main__':
    register()
    for i in BASES:print(i,prepare(i))
