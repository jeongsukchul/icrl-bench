"""Frozen E223–225 model sources, non-overlapping Lake banks and crossover metadata."""
import json
from itertools import product
from types import SimpleNamespace

import numpy as np

import cross_suite as old
from cross_suite import (A, METHODS, ROOT, REPO, SEEDS, SPLITS, TASK, cell, check,
                         digest, modeldir, out, plan_for, raw, write)

NEW = {223:190,224:195,225:209,226:210}
BASES = {**old.BASES, **NEW}
PLAN = REPO/'research/protocols/20261221_cross_recheck.md'
ES = {223:2026124223,224:2026124177,225:2026124209,226:2026124223}
MATCH_PLAN = REPO/'research/protocols/20261221_matched_policy.md'
NOTES = {
    226:'Four E210 estimators that cumulatively replayed the same ASTEROID history as E190 DPT·ASTEROID. Uses the same maps as E223. The 4 cells between the two direct policies were rechecked in E223 and reused.',
    223:'E190 frozen. New maps that overlap neither E218 nor the training maps. ID move invalidation 0, OOD 0.15. The same training seeds as before were used.',
    224:'Four stagewise cumulatively trained estimators of E195 and the existing E177 DPT·ASTEROID. Same evaluation tasks as E212; the four combinations between direct policies were reused after a check.',
    225:'The 6 policies of E209 were frozen. The estimators were trained by uniformly replaying the whole Student history. The E209 evaluation tasks are reused. Training·evaluation seeds and batches differ from E224.'}

def plan(i):
    if i==226:return MATCH_PLAN
    return PLAN if i in NEW else old.PLAN

def seeds(i):
    return (52,53,54) if i==225 else SEEDS

def cases(i):
    return list(product(METHODS,METHODS,seeds(i)))

def evaluation(i):
    return ES[i] if i in NEW else 2026124000+BASES[i]

def task(i):
    if i in (223,226):return ('MetaFrozenLake',2048,10,36)
    return TASK[177 if i in (224,225) else BASES[i]][:4]

def label(i):
    if i not in NEW:return old.label(i)
    return {226:'MetaFrozenLake E210 2048',223:'MetaFrozenLake 2048',224:'Alchemy E195',225:'Alchemy E209'}[i]+' cross success'

def expert(i):
    if i in (223,226):return old.EXPERT[190]+' [heuristic] Reaching the goal was designated as the switch event in evaluation.'
    return old.EXPERT[177 if i in (224,225) else BASES[i]]

def source(i,m):
    if i==226 and m in ("DPT",A):return 190
    if i==224 and m in ('DPT',A):return 177
    return BASES[i]

def training(e):
    return REPO/'research/protocols/20261221_success_memory.md' if e==209 else plan_for(e)

def models(i):
    if i not in NEW:return old.models(BASES[i])
    return {f'{s}/{m}':digest(modeldir(source(i,m),s)/(m+'.msgpack')) for s,m in product(seeds(i),METHODS)}

def guard(i):
    if i not in NEW:return old.guard(i)
    check(210 if i==226 else 190 if i==223 else 177)
    cfg=json.loads((out(i)/'manifest.json').read_text())
    assert cfg['protocol']==digest(plan(i))==digest(out(i)/'registered.md')
    assert cfg['reference']==BASES[i] and cfg['eval_seed']==evaluation(i)
    assert tuple(cfg['seeds'])==seeds(i) and cfg['trials_per_split']==task(i)[1]
    return cfg

def prepare(i):
    if i not in NEW:return old.prepare(i)
    guard(i)
    return (out(i)/'weights.json').is_file()

def reference(i,s,d,sp):
    if i in (223,226):
        with np.load(cell(i,s,d,d,sp)) as f:return {key:f[key] for key in f.files if key!='actions'}
    if i==225:
        path=raw(209,s,d,sp)
        assert digest(path)==json.loads((out(209)/'check.json').read_text())['sha256'][path.name]
        with np.load(path) as f:x=dict(f)
        assert x['seed']==s and x['method']==d and x['eval_seed']==evaluation(i) and x['split']==sp
        return x
    return old.original(source(i,d),s,d,sp)

def make_lakes():
    from screen_world import route,tasks
    from lake import generate_random_map
    from prefix_physics import lake_arrays
    previous=set()
    for sp in ('train',*SPLITS):
        worlds=tasks(72,sp)[0]
        if sp!='train':np.testing.assert_array_equal(worlds,old.original(190,42,'DPT',sp)['world'])
        previous.update(map(tuple,worlds))
    assert len(previous)==640
    n=task(223)[1]
    starts=np.random.default_rng(ES[223]+100).uniform(-1,1,(n,10,2))
    seed=2027124223
    for sp in SPLITS:
        maps=[]; ids=[]
        while len(maps)<n:
            g=tuple(generate_random_map(size=6,seed=seed))
            seed+=1
            if g in previous or len(route(g))>16:continue
            previous.add(g)
            maps.append(g)
            ids.append(seed-1)
        w=SimpleNamespace(n=n,task=np.array(maps),starts=starts)
        data=lake_arrays(w)
        # The original simulation expects an oracle array for training labels only.
        data['oracle'].fill(0)
        write(out(223)/(sp+'.npz'),world=w.task,starts=starts,**data)
        write(out(223)/(sp+'-maps.json'),generator_seeds=ids)
    assert len(previous)==640+2*n

def register(only_lake=False):
    studies={226:210} if only_lake else {i:e for i,e in NEW.items() if i!=226}
    for i,e in studies.items():
        protocol=plan(i)
        path=out(i)
        if (path/'manifest.json').exists():
            guard(i)
            continue
        path.mkdir(exist_ok=True)
        (path/'registered.md').write_bytes(protocol.read_bytes())
        name,n,k,h=task(i)
        write(path/'manifest.json',experiment_id=f'E{i}',comparison_suite=label(i),comparison_variable='donor x recipient',
              task=name,reference=e,baseline=A,methods=METHODS,donors=METHODS,seeds=seeds(i),attempt=1,protocol=digest(protocol),
              eval_seed=evaluation(i),trials_per_split=n,K=k,H=h,retained_history=True,splits=SPLITS,
              primary='OOD ASTEROID-FM first follow-up success donor interaction pp',threshold=5,expected_split_files=216,
              checkpoint_sources={m:source(i,m) for m in METHODS},updates=0,labels=0,training_budget='frozen',
              tags=['paired-eval','donor-crossover','heuristic-switch','frozen',name],
              template='verdict, full curves, paired comparisons, safety, overlap and W&B',
              trigger='suite_report.py after 216 split files and checks',expert=expert(i))
        with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as f:
            f.write(f'\n- E{i} {label(i)} · [Design](protocols/{protocol.name}) · [Registration](../runs/track_a_1215/families_1218/reports/E{i}/manifest.json) · {seeds(i)} · evaluation {evaluation(i)} · {n} each · K{k} H{h} · frozen\n')
    for i in studies:
        if prepare(i):
            assert models(i)==json.loads((out(i)/'weights.json').read_text())
            continue
        weights=models(i)
        for s,m in product(seeds(i),METHODS):
            e=source(i,m)
            meta=json.loads((modeldir(e,s)/(m+'.json')).read_text())
            assert meta['sha']==weights[f'{s}/{m}'] and meta['protocol']==digest(training(e))
            if i not in (223,226):
                for sp in SPLITS:
                    x=reference(i,s,m,sp)
                    assert x['protocol']==digest(training(e))
                    assert x['success'].shape==task(i)[1:3]
        if i==226:
            import lake_replay
            for s in seeds(i):lake_replay.source(s)
            for sp in SPLITS:bank(223,sp)
        if i==223:make_lakes()
        bank_dir=out(177 if i==224 else 209 if i==225 else 223)
        write(out(i)/'banks.json',**{sp:digest(bank_dir/(sp+'.npz')) for sp in SPLITS})
        write(out(i)/'weights.json',**weights)
        print(i, 'verified',len(weights),flush=True)


def bank(i,sp):
    path=out({223:223,224:177,225:209,226:223}[i])/(sp+'.npz')
    assert digest(path)==json.loads((out(i)/'banks.json').read_text())[sp]
    with np.load(path) as f:return {k:f[k] for k in f.files if k!='level'}


def verify_lake(w,sp,actions,reward,length):
    """Check every trajectory against map rows and the scheduled movement cancellations."""
    n,k,h=actions.shape
    assert actions.min()>=0 and actions.max()<=3
    pos=np.zeros((n,k,2),int)
    grid=np.asarray([[list(r) for r in m] for m in w['world']])
    moves=np.array([[1,0],[-1,0],[0,1],[0,-1]])
    alive=np.ones((n,k),bool)
    duration=np.zeros_like(length)
    goal=np.zeros_like(alive)
    for t in range(h):
        duration+=alive
        execute=alive & ~(w['slip'][:,:,t] & (sp=='OOD'))
        pos=np.clip(pos+moves[actions[:,:,t]]*execute[:,:,None],0,5)
        tile=grid[np.arange(n)[:,None],pos[:,:,0],pos[:,:,1]]
        goal|=tile=='G'
        alive&=(tile!='H') & (tile!='G')
    np.testing.assert_array_equal(goal,reward)
    np.testing.assert_array_equal(duration,length)


def reuse_direct(s,d,m,sp,cfg,i=224):
    src=223 if i==226 else 212
    path=cell(src,s,d,m,sp)
    assert digest(path)==json.loads((out(src)/'check.json').read_text())['sha256'][path.name]
    with np.load(path) as f:record=dict(f)
    assert record['method']==m and record['donor']==d and record['seed']==s and record['split']==sp
    assert record['eval_seed']==cfg['eval_seed'] and record['protocol']==digest(plan(src))
    write(cell(i,s,d,m,sp),**dict(record,protocol=cfg['protocol'],reused=src))


if __name__=='__main__':register()
