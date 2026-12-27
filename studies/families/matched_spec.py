"""Immutable registration and provenance of the shared-trajectory and z tests."""
from itertools import product
import numpy as np
from parity_spec import (REPO,ROOT,TASK,SEEDS,METHODS,check,digest,modeldir,out,raw,write,splits,json)
from cross_recheck import MATCH_PLAN as PLAN,training,old

BASE={227:191,228:180,229:185,230:181,231:209}
STAGE=tuple(m+'Stage' for m in METHODS[2:])
REPLAY=('Replay',)+METHODS[2:]
SWAP=('Drop','Zero','Shift','UsePoint','UseGaussian','UseGMM4')
def read(p):return json.loads(p.read_text())
def config(i):return read(out(i)/'manifest.json')
def guard(i):
    assert i in BASE
    check(177 if i==231 else BASE[i])
    c=config(i)
    assert digest(PLAN)==digest(out(i)/'registered.md')==c['protocol']
    assert c['reference']==BASE[i]
    return c
def label(i):
    if i==231:return 'Alchemy E209 latent test'
    env,_,_,h,*_=TASK[BASE[i]]
    return f'{env} H{h} shared student histories'
def anchor(i,s,m,sp):
    e=BASE[i]
    path=raw(e,s,m,sp)
    assert digest(path)==read(out(e)/'check.json')['sha256'][path.name]
    with np.load(path) as f:d=dict(f)
    assert d['protocol']==digest(training(e))
    assert d['seed']==s and d['method']==m and d['split']==sp
    return d
def register():
    for i,e in BASE.items():
        if (out(i)/'manifest.json').exists():
            guard(i)
            continue
        ref=read(out(e)/'manifest.json')
        seeds=ref['seeds']
        sp=ref['splits']
        controls=['DPT','ASTEROID','Replay','Point','Gaussian','GMM4'] if i==231 else ['DPT']
        new=['FM',*SWAP] if i==231 else ['ASTEROID',*STAGE,*REPLAY]
        weights={}
        for s,m in product(seeds,(*METHODS,'Replay') if i==231 else METHODS):
            path=modeldir(e,s)/(m+'.msgpack')
            meta=read(path.with_suffix('.json'))
            assert digest(path)==meta['sha'] and meta['protocol']==digest(training(e))
            weights[f'{s}/{m}']=meta['sha']
            for split in sp:
                d=anchor(i,s,m,split)
                assert d['eval_seed']==ref['eval_seed'] and d['reward'].shape==(128,ref['K'])
        root=out(i)
        root.mkdir(exist_ok=True)
        (root/'registered.md').write_bytes(PLAN.read_bytes())
        for s in seeds:modeldir(i,s).mkdir(parents=True,exist_ok=True)
        write(root/'manifest.json',experiment_id=f'E{i}',reference=e,comparison_suite=label(i),
            comparison_variable='latent intervention' if i==231 else 'estimator and exposure schedule',
            baseline='FM' if i==231 else 'Point',primary='ID FM - Shift' if i==231 else 'OOD distribution average - Point per schedule',
            methods=controls+new,reused=controls,fresh=new,weights=weights,protocol=digest(PLAN),attempt=1,
            updates=0 if i==231 else 4000,batch_size=0 if i==231 else 64,
            training_budget='frozen' if i==231 else '4000 x 64 per model, single collector per seed',
            retained_history=True,expected_split_files=(len(controls)+len(new))*len(sp)*3,
            tags=['paired-eval','latent-test' if i==231 else 'student-replay',ref['task']],
            expert=old.EXPERT[177 if i==231 else e],
            template='paired Return, undefined safety, baseline changes, per seed, full curves, W&B',
            trigger='matched_report after split, hash and provenance checks',
            **{k:ref[k] for k in ('task','eval_seed','seeds','K','H','splits','threshold','trials_per_split','labels')})
        with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as f:
            f.write(f'\n- E{i} {label(i)} · [Design](protocols/{PLAN.name}) · [Registration](../runs/track_a_1215/families_1218/reports/E{i}/manifest.json) · {seeds} · evaluation {ref["eval_seed"]} · 128 each · K{ref["K"]} H{ref["H"]}\n')
        print(i,label(i),guard(i)['expected_split_files'])
if __name__=='__main__':register()
