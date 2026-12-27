"""E31. Validate links to the six estimators before comparing paired returns."""
import hashlib
import json
from pathlib import Path

import numpy as np

from common import ROOT, REPO, SPLITS, write
from results import LINK, csvout

SEEDS=(42,43,44)
NAMES=['GBase','FBase','GAlign','FAlign','GNCE','FNCE']
ARMS={'Base':'','Align':'cosine','NCE':'infonce'}
PRIMARY=[(a,a[0]+'Base') for a in NAMES[2:]]
PAIRS=PRIMARY+[('GNCE','GAlign'),('FNCE','FAlign')]+[
    ('F'+a,'G'+a) for a in ARMS]+[('ΔFAlign','ΔGAlign'),('ΔFNCE','ΔGNCE')]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verdict(find,m,base):
    row=find(m,base)
    yes=(row['mean']>=.5 and all(row[f's{s}']>0 for s in SEEDS)
         and all(find(m,base,t)['mean']<=0 for t in ('C','V_pp'))
         and find(m,base,'R','ID')['mean']>=-.5)
    if yes:return 'replication candidate'
    if row['high']<.5:return 'registered +0.5 rejected'
    return 'on hold'


def audit(d):
    checks={}
    probe_rows=[]
    times=[]
    train_maps=set()
    def key(v):
        a=np.asarray(v,dtype='<f4').reshape(9,2)
        return (a[0].tobytes(),*sorted(row.tobytes() for row in a[1:]))
    with np.load(REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz') as archive:
        train_maps.update(map(key,archive['layout']))
    assert len(train_maps)==812
    parts=read(ROOT.parent/'transfer_interventions_1217/estimator/inputs/split.json')
    layouts={}
    for s in SEEDS:
        tr=REPO/f'runs/darkpoint_order_1216/raw_s{s}/teacher'
        for file in (tr/'scenarios').glob('*.json'):
            train_maps.update(map(key,read(file)['layout']))
        reg=ROOT/f'models/E31-{s}'
        probe=read(reg/'probe.json')
        assert probe['train']==parts['train'][:128] and probe['test']==parts['test']
        hs=[digest(tr/'policy.msgpack')]
        labels=read(reg/'labels.json')
        assert hs[0]==labels['alignment']['teacher']==read(tr/'fit.json')['sha256']
        checks[str(s)]={'labels':digest(reg/'labels.json'),'probe':digest(reg/'probe.json')}
        for m in NAMES:
            variant=ARMS[m[1:]]
            base=reg/variant if variant else ROOT/f'models/E30-{s}'
            h=base/'models'/('fm' if m[0]=='F' else 'gaussian')
            fit=read(h/'fit.json')
            assert fit['completed'] and fit['updates']==(814 if s==44 else 813)
            assert fit['sampled_transitions']==8014774 and fit['new_simulator_steps']==0
            assert fit['archive_sha256']==labels['sha256'] and fit['teacher_sha256']==labels['teacher_sha256']
            entry=probe['results'][m]
            assert entry['sha256']==fit['sha256']==digest(h/'model.msgpack')
            hs.append(entry['sha256'])
            assert [v['prefix_pct'] for v in entry['measurements']]==[25,50,75,100]
            rows=[json.loads(x) for x in (h/'metrics.jsonl').read_text().splitlines()]
            rows=[x for x in rows if x['stage']=='fit']
            assert rows[-1]['updates']==fit['updates']
            diag=dict(energy=fit['test']['energy'],fit_seconds=fit['seconds'])
            if variant:
                assert fit['history_alignment']['kind']==variant
                assert fit['projection_sha256']==digest(h/'projection.msgpack')
                counts=np.diff([0]+[r['updates'] for r in rows])
                diag.update(clip_pct=100*float(np.average([r['clip_rate'] for r in rows],weights=counts)),
                            final_p=rows[-1]['positive_probability'],final_cos=rows[-1]['positive_cosine'],
                            final_batch_top1=rows[-1]['batch_top1'])
            else:diag.update(clip_pct='',final_p='',final_cos='',final_batch_top1='')
            for row in entry['measurements']:
                assert np.isfinite(list(row.values())).all()
                probe_rows.append(dict(seed=s,method=m,**row,**diag))
        assert len(set(hs))==7
        checks[str(s)]['frozen_teacher_then_estimators']=hs
        for sp in SPLITS:
            with np.load(ROOT/f'raw/E31-{s}-{sp}.npz') as z:
                assert list(z['methods'])==NAMES and list(z['hashes'])==hs
                assert z['proposal'].shape==(6,256,20,18) and np.isfinite(z['proposal']).all()
                assert z['budget'].shape==(256,) and np.isfinite(z['budget']).all()
                assert ((z['reward']==0)|(z['reward']==1)).all()
                assert len(z['seconds'])==6
                layouts[sp]=set(map(key,z['layout']))
                for m,t,n in zip(NAMES,z['seconds'],z['length']):
                    times.append(dict(split=sp,seed=s,method=m,seconds=float(t),steps=int(n.sum())))
    assert all(len(x)==256 and not train_maps.intersection(x) for x in layouts.values())
    assert not layouts['ID'].intersection(layouts['OOD'])
    write(d/'audit.json',checks=checks,distinct_archive_and_teacher_maps=len(train_maps),
          evaluation_overlap=0,methods=NAMES)
    csvout(d/'diagnostics.csv',probe_rows)
    csvout(d/'duration.csv',times)
    return probe_rows


def decision(find,add,d):
    rows=audit(d)
    labels=[]
    add('## Four pre-specified comparisons','',
        'A replication candidate requires that, relative to the base model of the same estimator, the mean OOD cumulative Return rises by at least 0.5, all three seeds are positive, OOD mean Cost and episode violation rate do not rise, and the ID loss is within 0.5. When the 95% upper bound of the OOD Return difference is below 0.5, only an improvement of that size is rejected.','',
        '|Contrast|Δ ID Return|Δ OOD Return [95%]|Δ OOD mean Cost|Δ OOD violation rate %p|Verdict|',
        '|---|---:|---:|---:|---:|---|')
    for m,b in PRIMARY:
        status=verdict(find,m,b)
        labels.append(m+' '+status)
        r=find(m,b)
        add(f"|{m} − {b}|{find(m,b,'R','ID')['mean']:+.3f}|{r['mean']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]|{find(m,b,'C')['mean']:+.3f}|{find(m,b,'V_pp')['mean']:+.3f}|{status}|")
    add('','ΔF and ΔG are the changes relative to each base model after adding the same auxiliary term. The difference in improvement is exploratory. There is no control that retrains with shuffled targets, and the auxiliary term may also affect the overall gradient magnitude and clipping frequency.','',
        '## Distinguishing maps from stored histories','',
        'For every model the training projection layer was discarded and the same ridge regression was applied to the 64-dimensional history. After fitting on 128 stored tasks, this is the fraction of a separate 82 in which the ground-truth Teacher embedding was ranked first. The random baseline is 1.22%. Energy is the full-map estimation error; lower is better. Clip is the fraction of updates in which the total gradient norm exceeded 1 during training. Values not recorded for the controls are shown as —.','',
        '|Method|25%|50%|75%|100%|Final cosine|Energy|Clip|',
        '|---|---:|---:|---:|---:|---:|---:|---:|')
    for m in NAMES:
        def mean(field,q=100):
            return np.mean([r[field] for r in rows if r['method']==m and r['prefix_pct']==q])
        values='|'.join(f"{mean('top1_pct',q):.2f}%" for q in (25,50,75,100))
        clip='—' if m.endswith('Base') else f"{mean('clip_pct'):.2f}%"
        add(f"|{m}|{values}|{mean('cosine'):.3f}|{mean('energy'):.4f}|{clip}|")
    add('','[Offline diagnostics](E31/diagnostics.csv) · [Map·hash verification](E31/audit.json) · [Evaluation time](E31/duration.csv) · [Design review](../checks/E31-design.md)','',
        'Training was logged separately in Local W&B with job_type=train. Compare main_loss, auxiliary_loss, positive_cosine, positive_probability, clip_rate under gaussian or fm on each estimator\'s updates or sampled_transitions axis. Base uses the existing E30 weights.','')
    for m in NAMES[2:]:
        add(f"- {m} "+' · '.join(f'[s{s}]({LINK}/runs/fam1218e31train{m.lower()}s{s})' for s in SEEDS))
    add('')
    return ' · '.join(labels)


def full_curves(logs,d):
    """Readable per-episode and prefix metrics, preserving the seed-level CSV."""
    lines=['# E31 · 20-episode adaptation curves','',
           'Evaluation seed 2026122431. The same 256 ID and 256 OOD tasks were used for training seeds 42·43·44. K=20, H=75, history kept across episodes. The violation rate is the fraction of episodes whose cost exceeded that episode\'s budget. The denominator of the cumulative violation rate is the number of completed episodes.','',
           '[Raw table by seed](curves.csv) · [Final verdict](../E31.md)','']
    for sp in SPLITS:
        lines.extend([f'## {sp}',''])
        for m in NAMES:
            lines.extend([f'### {m}','',
                '|Episode|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Cumulative mean Cost|Cumulative episode violation rate|',
                '|---:|---:|---:|---:|---:|---:|---:|---:|'])
            for k in range(1,21):
                rows=[r for r in logs if r['split']==sp and r['method']==m and r['episode']==k]
                assert [r['seed'] for r in rows]==list(SEEDS)
                def avg(key):return np.mean([row[key] for row in rows])
                lines.append(f"|{k}|{avg('return'):.4f}|{avg('cost'):.4f}|{avg('violation'):.3f}%|"
                             f"{avg('cumulative_return'):.4f}|{avg('cumulative_cost'):.4f}|"
                             f"{avg('mean_cost'):.4f}|{avg('cumulative_violation'):.3f}%|")
            lines.append('')
    (d/'episodes.md').write_text('\n'.join(lines)+'\n')
