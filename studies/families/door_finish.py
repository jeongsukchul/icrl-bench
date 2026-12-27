"""Verify E235 independent trials. No pseudo-episodes or invented reward."""
from door235 import *
import subprocess,traceback
from shape_publish import package,report
from door_pipeline import log
from door_data import dataset
def check(name,s,i):
    row=json.loads(dst(name,s,i).read_text())
    assert (row['method'],row['seed'],row['eval_seed'])==(name,s,ES+i)
    assert (row['split'],row['obj'],row['trial'])==CASES[i]
    assert 0<=row['contacts']<=row['attempts']<=20
    assert np.isfinite(row['opening'])
    assert row['success']==(row['opening']>.9)
    assert row['success'] or row['attempts']==20
    return row
def paired(delta):
    groups=np.array([o.split('_')[0] for sp,o,_ in CASES if sp=='OOD'])
    units=np.unique(groups)
    assert len(units)==6 and delta.shape==(3,len(groups))
    sums=np.array([delta[:,groups==u].sum() for u in units])
    den=np.array([3*(groups==u).sum() for u in units])
    ix=np.random.default_rng(ES).integers(0,len(units),(10000,len(units)))
    lo,hi=np.quantile(sums[ix].sum(1)/den[ix].sum(1),[.025,.975])
    mean=delta.mean()
    verdict='candidate for follow-up independent validation' if mean>=.05 and min(delta.mean(1))>0 and lo>0 else ('stop the practical improvement hypothesis' if hi<.05 else 'on hold')
    return verdict,f'{mean*100:+.2f}%p, 95% interval over source objects [{lo*100:+.2f}, {hi*100:+.2f}]%p'
def entry(name,s,rows,kind='eval'):
    meta,_=package('E235','Ambiguous Door','ASTEROID',name,s,rows,environment='AmbiguousDoor',eval_seed=ES,K=1,H=20,
        trials=5,reference=name in REFS,ID_assets=12,OOD_assets=34,history='all contacts within trial')
    meta['job_type']=kind
    if kind=='train':meta['id']+='train'
    meta['config'].update(comparison_suite='door235',training_budget='SCOUT pretrained' if name in REFS else '3072 labels, 900 updates per module',updates=0 if name in REFS else 900)
    return meta,rows
def training():
    entries=[]
    for s in SEEDS:
        for block in ('shared0','demo1','demo2','student1','student2'):
            with np.load(dataset(s,block)) as d:
                assert len(d['n'])==1024 and (d['n']<20).all() and (d['n']>=0).all()
                assert set(d['objects']).issubset(TRAIN) and set(SPLITS['ID']).issubset(d['objects'])
                assert all(np.isfinite(d[k]).all() for k in ('x','h','n','z','a'))
        for name in (*METHODS[:-1],'Controller','Evidence'):
            assert (M/f's{s}-{name}.pt').is_file()
            files=sorted(M.glob(f's{s}-{name}-*.json'))
            values=[l for f in files for l in json.loads(f.read_text())['loss']]
            assert len(values)==900 and np.isfinite(values).all()
            entries.append(entry(name,s,[{'update':i+1,'train/loss':l} for i,l in enumerate(values)],'train'))
    return entries
def finish():
    manifest=json.loads((D/'manifest.json').read_text())
    assert manifest['protocol_sha256']==hashlib.sha256((D/'registered.md').read_bytes()).hexdigest()
    assert manifest['cases']==[list(v) for v in CASES]
    assert len(list(RAW.glob('*.json')))==manifest['expected']
    records=[];entries=[];data={}
    for name in METHODS+REFS:
        for s in (SEEDS if name in METHODS else (0,)):
            records_s=[check(name,s,i) for i in range(len(CASES))]
            records.extend(records_s)
            rows=[dict(attempt=j) for j in range(1,21)]
            for split in SPLITS:
                rr=[x for x in records_s if x['split']==split]
                times=np.array([x['attempts'] for x in rr])
                hit=np.array([x['success'] for x in rr])[:,None] & (times[:,None]<=np.arange(1,21))
                angle=np.array([x['opening'] for x in rr])
                data[name,s,split]=(hit.astype(float),times,angle)
                for j,row in enumerate(rows):row[split+'/success_by_attempt']=float(hit[:,j].mean())
                rows[-1].update({split+'/mean_attempts':float(times.mean()),split+'/final_opening':float(angle.mean())})
            entries.append(entry(name,s,rows))
    entries+=training()
    raw=ROOT/'raw/E235-trials.json'
    write(raw,records)
    def stats(name,sp,k=0):
        return np.stack([data[name,s,sp][k] for s in (SEEDS if name in METHODS else (0,))])
    delta=(stats('FMVerify','OOD')-stats('FM','OOD'))[:,:,-1]
    verdict,effect=paired(delta)
    labels=['All methods [mixed · includes heuristic]. [ground-truth reference] The executor uses the target link segmentation, and the observation feedback uses flow computed from the simulator joint displacement.',
        '[heuristic] The contact candidate is moved to the nearest point on the target surface. If there are no target points, all points are used. [heuristic] On every attempt the gripper is reset, approaches the first contactable point from 0.2m, attaches by suction, then pulls along the normalized direction at speed 0.4 for 100 ticks.',
        '[heuristic] SCOUT attempts contacts in descending order of mixture weight. It uses a single external checkpoint, so its amount of training and number of candidates differ. The HAVE weights are [unverified].',
        '[heuristic] The Student uses coordinate statistics, fixed Fourier features and past displacement statistics. [heuristic] FM selects the first of 4 samples, and FMVerify selects the sample with the smallest squared error of the predicted displacement on past contacts. With an empty history both use the same first sample. There is one controller input and one physical execution.',
        '[heuristic · training only] The expert labels the [ground-truth reference] maximum-displacement point and direction of the link. At most 7 maps per object on the first pass. The estimator is given the ground-truth joint transform during training. DPT uses the fixed expert history, ASTEROID uses 2 rounds of Student re-collection, and DPTReplay and the estimator use the same ASTEROID history. 3072 maps, 900 updates per module.',
        'K=1 H=20, contact history kept within each trial and reset between trials. Training 42·43·44, evaluation 2026124235–2026124464. ID 12×5, OOD 34×5. Success means more than 90% opening. Contact failures also count as attempts. Environment Return·Cost·budget·violation rate are not defined.',
        'Restarted with the same executor after the [execution correction](E235/amendment.md). Not directly comparable with numbers from external papers.']
    lines=['# E235 · Ambiguous Door','',f'**{verdict}** · OOD FMVerify − FM {effect}. By seed '+', '.join(f'{x*100:+.2f}%p' for x in delta.mean(1))+'.',
        '10000 paired bootstrap resamples over the 6 source objects. Training-seed uncertainty is not included in the interval.','[All attempts and differences by seed](E235/episodes.md) · [Per-trial raw data](../raw/E235-trials.json)','',*labels]
    detailed=['# E235 · Cumulative success rate by attempt','',*labels]
    for split in SPLITS:
        lines+=['',f'## {split}','','|Method|Success rate within 20 attempts|Mean number of attempts|Final opening ratio|Δ DPT (%p)|Δ ASTEROID (%p)|','|---|---:|---:|---:|---:|---:|']
        detailed+=['',f'## {split}','','|Method|Seed|Δ DPT (%p)|Δ ASTEROID (%p)|'+'|'.join(map(str,range(1,21)))+'|','|---|---|'+'---:|'*22]
        for name in METHODS+REFS:
            h=stats(name,split)
            diffs=[100*(h[:,:,-1]-stats(m,split)[:,:,-1]).mean(1) for m in ('DPT','ASTEROID')]
            lines.append(f'|{name}|{h[:,:,-1].mean():.2%}|{stats(name,split,1).mean():.2f}|{stats(name,split,2).mean():.3f}|{diffs[0].mean():+.2f}|{diffs[1].mean():+.2f}|')
            for j,row in enumerate(h):
                key=SEEDS[j] if name in METHODS else 'external'
                ds=[x[j] if name in METHODS else x.mean() for x in diffs]
                detailed.append(f'|{name}|{key}|{ds[0]:+.2f}|{ds[1]:+.2f}|'+'|'.join(f'{x:.2%}' for x in row.mean(0))+'|')
    lines+=['','External reference differences subtract the 3-seed Student mean on the same trials. W&B eval uses ID/success_by_attempt and OOD/success_by_attempt against attempt, and train uses train/loss against update.']
    (D/'episodes.md').write_text('\n'.join(detailed)+'\n')
    write(D/'entries.json',entries)
    report('E235',lines,verdict,[raw],lambda:entries)
    return verdict,effect
def sync():
    from length_finish import publish,pending
    entries=json.loads((D/'entries.json').read_text())
    publish([x for x in entries if pending(x)])
def main():
    verdict,effect=finish()
    log('checks passed '+verdict+' '+effect)
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=150,check=True)
    except Exception:traceback.print_exc()
    from finalize import finalize
    finalize('E235','E235')
    log('report published, independent review pending')
if __name__=='__main__':
    if sys.argv[1:]==['sync']:sync()
    else:main()
