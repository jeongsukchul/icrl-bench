"""E271. Couple FM base noise over time without freezing its history or its latent."""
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
import door_controls as prior
import door_student
import torch
from door_generalization import (CASES, ES, P, REPO, ROOT, SEEDS, Observed, Policy,
                                 R, patch, policy_trace, run, write)
from shape_publish import package, report

D = ROOT/'reports/E271'
RAW = ROOT/'raw/E271'
SOURCE = ROOT/'raw/E270-trials.json'
BS = 2026135271
FREEZE = {'FMHold1':1, 'FMHold12':12}
NEW = tuple(FREEZE)
NAMES = (*prior.NAMES, *NEW)
JOBS = list(itertools.product(SEEDS, NAMES))


def halted():
    return original.halted() or any((D/t).exists() for t in ('STOP','PAUSE'))


def log(msg):
    line = time.strftime('%F %T KST')+' | E271 '+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:
        print(line,file=f)
    print(line,flush=True)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def meta():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert prior.meta()==json.loads((prior.D/'manifest.json').read_text())
    assert digest(SOURCE)==json.loads((prior.D/'check.json').read_text())['sha256'][SOURCE.name]
    files=[Path(__file__),D/'registered.md',SOURCE,prior.D/'manifest.json',prior.D/'check.json',P/'door_controls.py']
    return dict(experiment_id='E271',comparison_suite='door271',comparison_variable='fm_noise_schedule',
                baseline='ASTEROID',methods=list(NAMES),seeds=list(SEEDS),attempt=1,eval_seed=ES,
                bootstrap_seed=BS,training_budget='E235 frozen, zero new updates',
                evaluation_protocol='K1 H20 E258 sensor, 12 ID and 34 OOD assets x5, within-trial history',
                primary='OOD FM minus FMHold1, secondary FM minus FMHold12',
                tags=['E271','icrl-comparison','door','frozen'],expected=6210,new_trials=1380,
                cases=[list(c) for c in CASES],template='paired differences, splits, objects, seeds, curves, W&B',
                trigger='all 6210 matched, common prefixes verified, frozen input hashes checked',
                sha256={str(p.relative_to(REPO)):digest(p) for p in files})


def path(s,m,i):
    return RAW/f'{s}-{m}-{i:03}.json'


def noise_hash(x):
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()


class Schedule:
    """Intercept only door_student's torch.randn call, drawing the same matrices as usual."""
    def __init__(self, start):
        self.start=start
        self.draws=[]
        self.used=[]
        self.anchor=None

    def __getattr__(self, key):
        return getattr(torch,key)

    def randn(self, *shape):
        assert shape==(4,12)
        fresh=torch.randn(*shape)
        self.draws.append(noise_hash(fresh))
        if len(self.draws)==self.start:
            self.anchor=fresh.clone()
        selected=fresh if self.anchor is None else self.anchor
        self.used.append(noise_hash(selected))
        return selected


def checked(x,s,m,i,ref):
    assert x['method']==m
    prior.checked(dict(x,method='FM'),s,'FM',i)
    k=FREEZE[m]
    n=x['attempts']
    draws=x['draws']
    assert len(draws)==n and len(set(draws))==n and all(len(h)==64 for h in draws)
    assert x['used']==[draws[min(j,k-1)] for j in range(n)]
    assert x['trace'][:k]==ref['trace'][:k]
    if min(n,ref['attempts'])<=k:
        assert (n,x['success'],x['opening'],x['contacts'])==(ref['attempts'],ref['success'],ref['opening'],ref['contacts'])
    else:
        assert x['trace'][k][0]==ref['trace'][k][0]
    return x


def reused():
    rows=json.loads(SOURCE.read_text())
    idx={(r['seed'],r['method'],r['eval_seed']-ES):r for r in rows}
    assert len(rows)==len(idx)==4830
    for s,m in prior.JOBS:
        for i in range(len(CASES)):
            prior.checked(idx[s,m,i],s,m,i)
    return idx


def worker(s,m,shard):
    assert s in SEEDS and m in NEW and shard in (0,1)
    assert meta()==json.loads((D/'manifest.json').read_text())
    obj=policy_trace(s,"FM")
    refs=reused()
    with Policy(obj).install():
        for i in range(shard,len(CASES),2):
            if halted():raise SystemExit(8)
            dest=path(s,m,i)
            if dest.exists():
                checked(json.loads(dest.read_text()),s,m,i,refs[s,"FM",i])
                continue
            split,key,trial=CASES[i]
            obj.trace=[]
            obj.base.choices=[]
            schedule=Schedule(FREEZE[m])
            sensor=Observed()
            with patch.object(R,'adapt_from_history',sensor), patch.object(door_student,'torch',schedule):
                y=run(None,key,ES+i)
            assert len(sensor.cache)==obj.trace[-1][0]
            row=dict(method=m,seed=s,split=split,obj=key,trial=trial,eval_seed=ES+i,trace=obj.trace,draws=schedule.draws,used=schedule.used,**y)
            write(dest,checked(row,s,m,i,refs[s,"FM",i]))
            print(time.strftime('%T'),m,s,i,flush=True)


def launch(job):
    args=list(map(str,job))
    with (ROOT/'logs'/('E271-'+'-'.join(args)+'.log')).open('a') as f:
        return subprocess.call([sys.executable,'-Bu',__file__,*args],stdout=f,stderr=subprocess.STDOUT)


def assess(stat):
    obj=np.array([key.split('_')[0] for sp,key,_ in CASES if sp=='OOD'])
    units,count=np.unique(obj,return_counts=True)
    assert len(units)==6
    picks=np.random.default_rng(BS).integers(6,size=(30000,6))
    fm=stat('FM')[:,:,-1]
    labels=[]; lines=[]
    for m in NEW:
        d=fm-stat(m)[:,:,-1]
        assert d.shape==(3,170)
        sums=np.array([d[:,obj==u].mean(0).sum() for u in units])
        lo,hi=np.quantile(sums[picks].sum(1)/count[picks].sum(1),[.0125,.9875])
        if d.mean()>=.05 and lo>0 and d.mean(1).min()>0:
            label='candidate resampling gain'
        elif d.mean()<=-.05 and hi<0 and d.mean(1).max()<0:
            label='candidate fixed gain'
        elif hi<.05:
            label='stop the claim of +5%p from resampling'
        else:
            label='on hold'
        labels.append(label)
        lines.append(f'- FM − {m} {d.mean()*100:+.2f}%p [{lo*100:+.2f}, {hi*100:+.2f}], by seed '+', '.join(f'{v*100:+.2f}' for v in d.mean(1))+'%p')
        lines.append('  - by source object '+', '.join(f'{u} {d[:,obj==u].mean()*100:+.2f}%p' for u in units))
    late=stat('FM')[:,:,11]==0
    assert np.array_equal(late,stat('FMHold12')[:,:,11]==0)
    num=int(late.sum())
    totals=[int(stat(m)[:,:,-1][late].sum()) for m in ('FM','FMHold12')]
    lines.append(f'- Of the {num} common OOD cases without success in 12 attempts, later successes were FM {totals[0]} and FMHold12 {totals[1]}. The primary and secondary verdicts each used all 510 cases.')
    return f'primary contrast {labels[0]} · secondary after 12 attempts {labels[1]}',lines


def finish():
    assert not halted() and json.loads((D/'manifest.json').read_text())==meta()
    assert len(list(RAW.glob('*.json')))==1380
    idx=reused()
    rows=[];arrays={};entries=[]
    for s,m in JOBS:
        rr=[checked(json.loads(path(s,m,i).read_text()),s,m,i,idx[s,"FM",i]) if m in NEW else idx[s,m,i] for i in range(len(CASES))]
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
        conf,_=package('E271','Door FM noise schedule','ASTEROID',m,s,metrics,environment='AmbiguousDoor',K=1,H=20,eval_seed=ES,history='all contacted transitions, within trial',ID_assets=12,OOD_assets=34,trials=5)
        conf['config'].update(comparison_suite='door271',comparison_variable='fm_noise_schedule',source='new' if m in NEW else 'E270',training_budget='E235 frozen, zero new updates')
        conf['job_type']='eval'
        entries.append((conf,metrics))
    def stat(m,sp='OOD',k=0):
        return np.stack([arrays[s,m,sp][k] for s in SEEDS])
    assert len(rows)==6210 and len(entries)==27
    schedules={(r['seed'],r['eval_seed'],r['method']):r['draws'] for r in rows if r['method'] in FREEZE}
    for s in SEEDS:
        for i in range(len(CASES)):
            x,y=[schedules[s,ES+i,m] for m in NEW]
            common=min(len(x),len(y))
            assert x[:common]==y[:common]
    verdict,contrasts=assess(stat)
    for m,k in FREEZE.items():
        pairs=[(r,idx[r['seed'],'FM',r['eval_seed']-ES]) for r in rows if r['method']==m and r['attempts']>k]
        changed=sum(r['trace'][k][1]!=b['trace'][k][1] for r,b in pairs)
        contrasts.append(f'- {m} · Contrast complete up to the common prefix of {k} attempts for ID and OOD. Command hash changed right after in {changed}/{len(pairs)} cases. Even if the command before surface correction differs, it cannot be concluded that the actual contact or mode differed.')
    rules=(D/'registered.md').read_text().split('## Fixed conditions')[1].split('## Pre-registered verdict')[0].strip()
    notes=[rules,'Existing objects and training seeds reused. The 12-attempt boundary was chosen from earlier results. Even with the same noise, the code changes with the history. 30000 paired resamples per each of the 6 source objects, two-sided 97.5% interval. Training-seed uncertainty is not reflected. Object extrapolation and an FM-specific advantage are [unverified].']
    lines=['# E271 · Ambiguous Door initial-noise resampling contrast','',f'**{verdict}**','','[mixed · includes heuristic] all arms. Shows the OOD success-rate difference and the differences in the order of training seeds 42·43·44.',*contrasts,'','[All attempts and contrasts by seed](E271/episodes.md) · [Per-trial data](../raw/E271-trials.json)','',*notes]
    details=['# E271 · Cumulative success rate by attempt','',*notes]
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
    raw=ROOT/'raw/E271-trials.json'
    write(raw,rows);write(D/'entries.json',entries)
    (D/'episodes.md').write_text('\n'.join(details)+'\n')
    report('E271',lines,verdict,[raw],lambda:entries)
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
                    (D/'status.md').write_text('# E271\n\n'+time.strftime('%F %T KST')+' · '+status+'\n\n[Design](registered.md)\n')
                    if not pending:break
                    cf.wait(pending,timeout=30)
            if halted():raise SystemExit(8)
            assert not bad
            finish()
        try:subprocess.run([sys.executable,__file__,'sync'],check=True,timeout=120)
        except Exception:traceback.print_exc()
        if halted():raise SystemExit(8)
        from finalize import finalize
        finalize('E271','E271')
        log('Report publication complete')


if __name__=='__main__':
    if halted():raise SystemExit(8)
    if sys.argv[1]=='register':
        assert not (D/'manifest.json').exists()
        assert (D/'registered.md').read_bytes()==(REPO/'research/protocols/20261222_door_noise.md').read_bytes()
        reused()
        write(D/'manifest.json',meta())
    elif sys.argv[1]=='sync':sync()
    elif sys.argv[1]=='pipeline':pipeline()
    else:worker(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
