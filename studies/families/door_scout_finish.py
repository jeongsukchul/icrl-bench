"""E262 paired baseline. One external checkpoint, no artificial seed replication."""
import json
import subprocess
import sys
import traceback

import numpy as np

from door_scout import (BS, CASES, D, ES, NAMES, RAW, ROOT, SEEDS, SOURCE,
                        STEPS, TOTAL, check_first, guard, log, meta)
from shape_publish import package, report


def paired(d, units):
    assert d.shape == (3,170)
    ids, group, sizes = np.unique(units, return_inverse=True, return_counts=True)
    assert len(ids) == 6
    sums = np.bincount(group, weights=d.mean(0))
    draws = np.random.default_rng(BS).integers(0,6,(30000,6))
    lo, hi = np.quantile(sums[draws].sum(1)/sizes[draws].sum(1), [.025,.975])
    per = d.mean(1)
    if d.mean() >= .05 and lo > 0 and per.min() > 0:
        label = 'candidate SCOUT advantage'
    elif d.mean() <= -.05 and hi < 0 and per.max() < 0:
        label = 'candidate FMVerify advantage'
    else:
        label = 'on hold'
    return label, f'{100*d.mean():+.2f}%p [{100*lo:+.2f}, {100*hi:+.2f}]', per


def validate(x, name, i, seed):
    assert [x['split'],x['obj'],x['trial']] == CASES[i]
    assert (x['method'],x['seed'],x['eval_seed']) == (name,seed,ES+i)
    assert 1 <= x['attempts'] == len(x['trace']) <= 20
    assert np.isfinite(x['opening']) and x['success'] == (x['opening'] > .9)
    assert x['success'] or x['attempts'] == 20
    assert 0 <= x['contacts'] <= x['attempts']
    if name not in STEPS:
        return
    n = 0
    maximum = 1 if name == 'SCOUT5One' else 4800
    for step in x['trace']:
        assert step['n'] == n and len(step['cloud']) == 64
        assert len(step['top']) == 6 and np.isfinite(step['top']).all()
        assert 1 <= step['tested'] <= maximum and (step['hit'] or step['tested'] == maximum)
        n += int(step['hit'])
    assert x['contacts'] == n


def finish():
    guard()
    assert json.loads((D/'manifest.json').read_text()) == meta()
    assert len(list(RAW.glob('*.json'))) == TOTAL
    rows = json.loads(SOURCE.read_text())
    index = {(x['method'],x['seed'],x['eval_seed']):x for x in rows}
    assert len(index) == len(rows) == 9660
    for i in range(len(CASES)):
        first = None
        for name in STEPS:
            row = json.loads((RAW/f'{name}-{i:03d}.json').read_text())
            validate(row, name, i, 0)
            first = first or row['trace'][0]
            check_first(first, row['trace'][0])
            rows.append(row)
            index[name,0,ES+i] = row
    assert len(rows) == len(index) == 10810
    entries, data = [], {}
    def seeds(name):
        return (0,) if name in STEPS else SEEDS
    def stack(name, split, k=0):
        return np.stack([data[name,s,split][k] for s in seeds(name)])
    def scores(name, split='OOD'):
        return stack(name,split)[:,:,-1]
    for name in NAMES:
        for s in seeds(name):
            group = [index[name,s,ES+i] for i in range(len(CASES))]
            for i,x in enumerate(group):
                validate(x,name,i,s)
            metrics = [dict(attempt=j+1) for j in range(20)]
            for sp,size in [('ID',60),('OOD',170)]:
                sub = [x for x in group if x['split']==sp]
                assert len(sub)==size
                length = np.array([x['attempts'] for x in sub])
                angle = np.array([x['opening'] for x in sub])
                hit = ((angle[:,None]>.9) & (length[:,None]<=np.arange(1,21))).astype(float)
                data[name,s,sp] = hit,length,angle
                for j,m in enumerate(metrics):
                    m[sp+'/success_by_attempt'] = float(hit[:,j].mean())
                metrics[-1].update({sp+'/mean_attempts':float(length.mean()),sp+'/final_opening':float(angle.mean())})
                if name in STEPS:
                    tests = [a['tested'] for x in sub for a in x['trace']]
                    metrics[-1][sp+'/mean_contact_tests'] = float(np.mean(tests))
            conf,_ = package('E262','Door SCOUT baseline','ASTEROID',name,s,metrics,
                             environment='AmbiguousDoor',K=1,H=20,eval_seed=ES,
                             history='ignored' if name=='SCOUT0' else 'within trial',
                             ID_assets=12,OOD_assets=34,trials=5)
            conf['job_type']='eval'
            conf['config'].update(comparison_suite='door262',comparison_variable='policy_feedback_contact',
                                  training_budget='frozen, zero weight updates',
                                  source='door.pt external' if name in STEPS else 'E260 verified',
                                  feedback='joint' if name=='SCOUT5Joint' else ('none' if name=='SCOUT0' else 'observed'),
                                  ttt_steps=STEPS.get(name,0))
            entries.append((conf,metrics))
    assert len(entries)==47
    units = np.array([key.split('_')[0] for sp,key,_ in CASES if sp=='OOD'])
    label, interval, by_seed = paired(scores('SCOUT5One')-scores('FMVerify'),units)
    verdict = 'OOD comparison with 1 contact candidate · '+label
    rules = (D/'registered.md').read_text().split('## Fixed conditions')[1].split('## Pre-registered verdict')[0].strip()
    notes = [rules,'The existing E260 primary contrast and verdict are kept. Two-sided 95% interval from 30,000 paired resamples over the 6 OOD source objects, which does not include training-seed uncertainty. The single external model was contrasted with the per-trial mean of 3 seeds of our own model. This is an exploratory comparison reusing the E260 evaluation worlds.']
    lines = ['# E262 · Ambiguous Door SCOUT contrast','',f'**{verdict}**',
             f'Primary contrast SCOUT5One − FMVerify {interval}, versus training seeds 42·43·44 '+', '.join(f'{100*v:+.2f}%p' for v in by_seed),
             '[All attempts and comparisons by seed](E262/episodes.md) · [Per-trial data](../raw/E262-trials.json)','',*notes,
             '', '### OOD secondary contrasts [mixed · includes heuristic]']
    for a,b in [('SCOUT5Joint','SCOUT5'),('SCOUT5','SCOUT5One'),('SCOUT5','SCOUT0'),('SCOUT5','SCOUT1')]:
        prefix = '[ground-truth reference] ' if a.endswith('Joint') else ''
        lines.append(f'- {prefix}{a} − {b} {100*(scores(a)-scores(b)).mean():+.2f}%p')
    details = ['# E262 · Cumulative success rate and paired differences', '', *notes]
    for sp in ('ID','OOD'):
        lines += ['',f'## {sp}', '', '|Method [mixed · includes heuristic]|Success rate|Mean attempts|Final opening rate|Δ DPT (%p)|Δ ASTEROID (%p)|Mean contact candidates checked/attempt|',
                  '|---|---:|---:|---:|---:|---:|---:|']
        details += ['',f'## {sp}', '', '|Method [mixed · includes heuristic]|Seed|Δ DPT (%p)|Δ ASTEROID (%p)|'+'|'.join(map(str,range(1,21)))+'|','|---|---|'+'---:|'*22]
        for name in NAMES:
            title = name + (' [ground-truth reference]' if name=='SCOUT5Joint' else '')
            ds = [100*(scores(name,sp)-scores(ref,sp)).mean(1) for ref in ('DPT','ASTEROID')]
            tests = '1.00'
            if name in STEPS:
                tests = f"{np.mean([a['tested'] for x in rows if x['method']==name and x['split']==sp for a in x['trace']]):.2f}"
            lines.append(f'|{title}|{scores(name,sp).mean():.2%}|{stack(name,sp,1).mean():.2f}|{stack(name,sp,2).mean():.2%}|{ds[0].mean():+.2f}|{ds[1].mean():+.2f}|{tests}|')
            for j,s in enumerate(seeds(name)):
                dif = [x.mean() if name in STEPS else x[j] for x in ds]
                details.append(f'|{title}|{s or "external"}|{dif[0]:+.2f}|{dif[1]:+.2f}|'+
                               '|'.join(f'{v:.2%}' for v in stack(name,sp)[j].mean(0))+'|')
    lines += ['', '## OOD success rate by source object [mixed · includes heuristic]', '',
              '|Method|'+ '|'.join(np.unique(units))+'|','|---|'+'---:|'*6]
    for name in NAMES:
        title = name + (' [ground-truth reference]' if name=='SCOUT5Joint' else '')
        lines.append(f'|{title}|'+ '|'.join(f'{scores(name)[:,units==u].mean():.2%}' for u in np.unique(units))+'|')
    lines += ['','W&B horizontal axis attempt, ID/success_by_attempt and OOD/success_by_attempt. The single contact candidate of our own model is an execution setting.']
    raw = ROOT/'raw/E262-trials.json'
    for file, payload in [(raw,rows),(D/'entries.json',entries)]:
        temp = file.with_suffix('.tmp')
        temp.write_text(json.dumps(payload,allow_nan=False,ensure_ascii=False))
        temp.replace(file)
    (D/'episodes.md').write_text('\n'.join(details)+'\n')
    report('E262',lines,verdict,[raw],lambda:entries)
    log('check '+verdict+' '+interval)


if __name__ == '__main__':
    if sys.argv[1:] == ['sync']:
        from length_finish import publish,pending
        publish([e for e in json.loads((D/'entries.json').read_text()) if pending(e)])
    else:
        finish()
        try:
            subprocess.run([sys.executable,__file__,'sync'],check=True,timeout=150)
        except Exception:
            traceback.print_exc()
        guard()
        from finalize import finalize
        finalize('E262','E262')
        log('Report publication complete')
