"""E270. Complete the two deterministic controls missing under E258 sensing."""
import concurrent.futures as cf
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import door_generalization as original
from door_generalization import (CASES, ES, P, REPO, ROOT, SEEDS, Observed, Policy,
                                 R, patch, policy_trace, run, write)
from door_data import dataset
from door_student import checkpoint
from shape_publish import package, report

D = ROOT/'reports/E270'
RAW = ROOT/'raw/E270'
SOURCE = ROOT/'raw/E258-trials.json'
BS = 2026135270
NEW = ('Point', 'DPTReplay')
NAMES = ('DPT','ASTEROID',*NEW,'FM','Gaussian','GMM4')
JOBS = list(itertools.product(SEEDS, NAMES))


def halted():
    return original.halted() or any((D/t).exists() for t in ('STOP','PAUSE'))


def log(msg):
    line = time.strftime('%F %T KST')+' | E270 '+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:
        print(line,file=f)
    print(line,flush=True)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def meta():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert original.meta()==json.loads((original.D/'manifest.json').read_text())
    assert digest(SOURCE)==json.loads((original.D/'check.json').read_text())['sha256'][SOURCE.name]
    files=[Path(__file__),D/'registered.md',SOURCE,original.D/'manifest.json',original.D/'check.json']
    for s in SEEDS:
        files.extend(checkpoint(s,m) for m in NEW)
        files.extend(dataset(s,b) for b in ('shared0','student1','student2'))
    return dict(experiment_id='E270',comparison_suite='door270',comparison_variable='frozen_policy',
                baseline='ASTEROID',methods=list(NAMES),seeds=list(SEEDS),attempt=1,eval_seed=ES,
                bootstrap_seed=BS,training_budget='E235 frozen, zero new updates',
                evaluation_protocol='K1 H20 E258 sensor, 12 ID and 34 OOD assets x5, within-trial history',
                primary='OOD success FM - Point and FM - DPTReplay',
                tags=['E270','icrl-comparison','door','frozen'],expected=4830,new_trials=1380,
                cases=[list(c) for c in CASES],template='paired differences, splits, objects, seeds, curves, W&B',
                trigger='all 4830 matched, frozen input hashes checked',
                sha256={str(p.relative_to(REPO)):digest(p) for p in files})


def path(s,m,i):
    return RAW/f'{s}-{m}-{i:03}.json'


def checked(x,s,m,i):
    assert (x['method'],x['seed'],x['eval_seed'])==(m,s,ES+i)
    assert (x['split'],x['obj'],x['trial'])==CASES[i]
    assert 0<=x['contacts']<=x['attempts']<=20 and len(x['trace'])==x['attempts']
    assert np.isfinite(x['opening']) and x['success']==(x['opening']>.9)
    assert x['success'] or x['attempts']==20
    last=0
    for j,(n,k,b,*extra) in enumerate(x['trace']):
        assert n in (last,last+1) and n<=j and len(k)==64
        assert b==(0 if m in original.GENERATORS else None)
        last=n
    assert x['contacts'] in (last,last+1)
    return x


def reused():
    rows=json.loads(SOURCE.read_text())
    idx={(r['seed'],r['method'],r['eval_seed']-ES):r for r in rows if r['method'] in NAMES}
    assert len(rows)==7590 and len(idx)==3450
    for key,r in idx.items():
        assert key[1] not in NEW
        checked(r,*key)
    return idx


def worker(s,m,shard):
    assert s in SEEDS and m in NEW and shard in (0,1)
    assert meta()==json.loads((D/'manifest.json').read_text())
    obj=policy_trace(s,m)
    with Policy(obj).install():
        for i in range(shard,len(CASES),2):
            if halted():raise SystemExit(8)
            dest=path(s,m,i)
            if dest.exists():
                checked(json.loads(dest.read_text()),s,m,i)
                continue
            split,key,trial=CASES[i]
            obj.trace=[]
            sensor=Observed()
            with patch.object(R,'adapt_from_history',sensor):
                y=run(None,key,ES+i)
            assert len(sensor.cache)==obj.trace[-1][0]
            row=dict(method=m,seed=s,split=split,obj=key,trial=trial,eval_seed=ES+i,trace=obj.trace,**y)
            write(dest,checked(row,s,m,i))
            print(time.strftime('%T'),m,s,i,flush=True)


def launch(job):
    args=list(map(str,job))
    with (ROOT/'logs'/('E270-'+'-'.join(args)+'.log')).open('a') as f:
        return subprocess.call([sys.executable,'-Bu',__file__,*args],stdout=f,stderr=subprocess.STDOUT)


def assess(stat):
    obj=np.array([key.split('_')[0] for sp,key,_ in CASES if sp=='OOD'])
    units,count=np.unique(obj,return_counts=True)
    assert len(units)==6
    picks=np.random.default_rng(BS).integers(6,size=(30000,6))
    fm=stat('FM')[:,:,-1]
    passes=[]; stops=[]; lines=[]
    for m in NEW:
        d=fm-stat(m)[:,:,-1]
        assert d.shape==(3,170)
        sums=np.array([d[:,obj==u].mean(0).sum() for u in units])
        lo,hi=np.quantile(sums[picks].sum(1)/count[picks].sum(1),[.0125,.9875])
        passes.append(d.mean()>=.05 and lo>0 and d.mean(1).min()>0)
        stops.append(hi<.05)
        lines.append(f'- FM − {m} {d.mean()*100:+.2f}%p [{lo*100:+.2f}, {hi*100:+.2f}], by seed '+', '.join(f'{v*100:+.2f}' for v in d.mean(1))+'%p')
        lines.append('  - by source object '+', '.join(f'{u} {d[:,obj==u].mean()*100:+.2f}%p' for u in units))
    verdict='candidate FM combination gain over both contrasts' if all(passes) else 'stop the claim of +5%p over both contrasts at once' if any(stops) else 'on hold'
    if not all(fm.mean()>stat(m)[:,:,-1].mean() for m in NAMES[:2]):
        verdict+=' · practical advantage on hold'
    return verdict,lines


def finish():
    assert not halted() and json.loads((D/'manifest.json').read_text())==meta()
    assert len(list(RAW.glob('*.json')))==1380
    idx=reused()
    rows=[];arrays={};entries=[]
    for s,m in JOBS:
        rr=[checked(json.loads(path(s,m,i).read_text()),s,m,i) if m in NEW else idx[s,m,i] for i in range(len(CASES))]
        rows.extend(rr)
        metrics=[{'attempt':j} for j in range(1,21)]
        for sp in ['ID','OOD']:
            group=[r for r in rr if r['split']==sp]
            lengths=np.array([r['attempts'] for r in group])
            angles=np.array([r['opening'] for r in group])
            hit=(np.array([r['success'] for r in group])[:,None] & (lengths[:,None]<=np.arange(1,21))).astype(float)
            arrays[s,m,sp]=hit,lengths,angles
            for j,line in enumerate(metrics):line[sp+'/success_by_attempt']=float(hit[:,j].mean())
            metrics[-1].update({sp+'/mean_attempts':float(lengths.mean()),sp+'/final_opening':float(angles.mean())})
        conf,_=package('E270','Door deterministic controls','ASTEROID',m,s,metrics,environment='AmbiguousDoor',K=1,H=20,eval_seed=ES,history='all contacted transitions, within trial',ID_assets=12,OOD_assets=34,trials=5)
        conf['config'].update(comparison_suite='door270',comparison_variable='frozen_policy',source='new' if m in NEW else 'E258',training_budget='E235 frozen, zero new updates')
        conf['job_type']='eval'
        entries.append((conf,metrics))
    def stat(m,sp='OOD',k=0):
        return np.stack([arrays[s,m,sp][k] for s in SEEDS])
    assert len(rows)==4830 and len(entries)==21
    verdict,contrasts=assess(stat)
    rules=(D/'registered.md').read_text().split('## Fixed conditions')[1].split('## Pre-registered verdict')[0].strip()
    notes=[rules,'Existing objects and training seeds reused. 30000 paired resamples per each of the 6 source objects, two-sided 97.5% interval. Training-seed uncertainty is not reflected. Object extrapolation and an FM-specific advantage are [unverified].']
    lines=['# E270 · Ambiguous Door point estimate and direct-action contrast on the same records','',f'**{verdict}**','','[mixed · includes heuristic] all arms. Shows the OOD success-rate difference and the differences in the order of training seeds 42·43·44.',*contrasts,'','[All attempts and contrasts by seed](E270/episodes.md) · [Per-trial data](../raw/E270-trials.json)','',*notes]
    details=['# E270 · Cumulative success rate by attempt','',*notes]
    for sp in ('ID','OOD'):
        lines+=['',f'## {sp}','','|Method|Success rate|Mean attempts|Final opening ratio|Δ DPT (%p)|Δ ASTEROID (%p)|','|---|---:|---:|---:|---:|---:|']
        details+=['',f'## {sp}','','|Method|Seed|Δ DPT (%p)|Δ ASTEROID (%p)|'+'|'.join(map(str,range(1,21)))+'|','|---|---|'+'---:|'*22]
        for m in NAMES:
            h=stat(m,sp)
            dpt,ast=[(h-stat(b,sp))[:,:,-1].mean(1)*100 for b in NAMES[:2]]
            lines.append(f'|{m} [mixed · includes heuristic]|{h[:,:,-1].mean():.2%}|{stat(m,sp,1).mean():.2f}|{stat(m,sp,2).mean():.3f}|{dpt.mean():+.2f}|{ast.mean():+.2f}|')
            for j,s in enumerate(SEEDS):
                details.append(f'|{m} [mixed · includes heuristic]|{s}|{dpt[j]:+.2f}|{ast[j]:+.2f}|'+'|'.join(f'{v:.2%}' for v in h[j].mean(0))+'|')
    lines+=['','In W&B, compare ID/success_by_attempt and OOD/success_by_attempt with attempt on the horizontal axis.']
    raw=ROOT/'raw/E270-trials.json'
    write(raw,rows);write(D/'entries.json',entries)
    (D/'episodes.md').write_text('\n'.join(details)+'\n')
    report('E270',lines,verdict,[raw],lambda:entries)
    log('check '+verdict)
def sync():
    from length_finish import publish,pending
    publish([e for e in json.loads((D/'entries.json').read_text()) if pending(e)])


def pipeline():
    with (D/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert meta()==json.loads((D/'manifest.json').read_text())
        if halted():raise SystemExit(8)
        if not (D/'check.json').exists():
            with cf.ThreadPoolExecutor(max_workers=12) as pool:
                jobs={pool.submit(launch,j):j for j in itertools.product(SEEDS,NEW,range(2))}
                while True:
                    pending=[f for f in jobs if not f.done()]
                    bad=[jobs[f] for f in jobs if f.done() and f.result()!=0]
                    count=len(list(RAW.glob('*.json')))
                    status=f'{count}/1380 newly saved, in progress {len(pending)}, abnormal exits {bad}'
                    log(status)
                    (D/'status.md').write_text('# E270\n\n'+time.strftime('%F %T KST')+' · '+status+'\n\n[Design](registered.md)\n')
                    if not pending:break
                    cf.wait(pending,timeout=30)
            if halted():raise SystemExit(8)
            assert not bad
            finish()
        try:subprocess.run([sys.executable,__file__,'sync'],check=True,timeout=120)
        except Exception:traceback.print_exc()
        if halted():raise SystemExit(8)
        from finalize import finalize
        finalize('E270','E270')
        log('Report publication complete')


if __name__=='__main__':
    if halted():raise SystemExit(8)
    if sys.argv[1]=='register':
        assert not (D/'manifest.json').exists()
        assert (D/'registered.md').read_bytes()==(REPO/'research/protocols/20261222_door_controls.md').read_bytes()
        reused()
        write(D/'manifest.json',meta())
    elif sys.argv[1]=='sync':sync()
    elif sys.argv[1]=='pipeline':pipeline()
    else:worker(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
