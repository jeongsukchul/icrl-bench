"""E272. Paired diagnostic of public response and relative return on fresh evaluation seeds."""
import io, re
from functools import partial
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
import door_noise as prior
from door_noise import Schedule
import door_student
import torch
from door_generalization import (CASES, P, REPO, ROOT, SEEDS, Observed, Policy,
                                 R, patch, policy_trace, run, write)
from shape_publish import package, report

D = ROOT/'reports/E272'
RAW = ROOT/'raw/E272'
ES, BS = 2026140272, 2026141272
NAMES = ('DPT','ASTEROID','Point','DPTReplay','FM','FMHold1')
JOBS = list(itertools.product(SEEDS, NAMES))


def halted():
    return original.halted() or any((D/t).exists() for t in ('STOP','PAUSE'))


def log(msg):
    line = time.strftime('%F %T KST')+' | E272 '+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:
        print(line,file=f)
    print(line,flush=True)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def meta():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert prior.meta()==json.loads((prior.D/'manifest.json').read_text())
    files=[Path(__file__),D/'registered.md',D/'attempt1'/'manifest.json',D/'log_repair.md',prior.D/'manifest.json',P/'door_noise.py']
    return dict(experiment_id='E272',comparison_suite='door272',comparison_variable='first_reaction_rank',
                baseline='ASTEROID',methods=list(NAMES),seeds=list(SEEDS),attempt=2,eval_seed=ES,
                bootstrap_seed=BS,training_budget='E235 frozen, zero new updates',
                evaluation_protocol='K1 H20 E258 sensor, 12 ID and 34 OOD assets x5, within-trial history',
                primary='OOD paired policy assignment vs random by first public RMS',
                tags=['E272','icrl-comparison','door','frozen'],expected=4140,new_trials=4140,
                cases=[list(c) for c in CASES],template='paired differences, splits, objects, seeds, curves, W&B',
                trigger='all 4140 matched, common prefixes verified, frozen input hashes checked',
                sha256={str(p.relative_to(REPO)):digest(p) for p in files})


def path(s,m,i):
    return RAW/f'{s}-{m}-{i:03}.json'


class Sensor(Observed):
    """Record what the policy saw at the second decision, without altering the rollout."""
    first = None
    calls = 0

    def __call__(self, *args, **kwargs):
        h,n=super().__call__(*args,**kwargs)
        self.calls+=1
        if self.calls==2:
            assert n in (0,1)
            self.first=h[0,-12:].tolist() if n else [0.]*12
        return h,n


def checked(x,s,m,i):
    assert (x['method'],x['seed'],x['eval_seed'])==(m,s,ES+i)
    assert (x['split'],x['obj'],x['trial'])==CASES[i]
    assert 0<=x['contacts']<=x['attempts']<=20 and len(x['trace'])==x['attempts']
    assert np.isfinite(x['opening']) and x['success']==(x['opening']>.9)
    assert x['success'] or x['attempts']==20
    last=0
    for j,(n,k,b) in enumerate(x['trace']):
        assert n in (last,last+1) and n<=j and len(k)==64
        assert b==(0 if m.startswith('FM') else None)
        last=n
    assert x['contacts'] in (last,last+1)
    assert len(x['first'])==12 and np.isfinite(x['first']).all() and np.isfinite(x['angle'])
    if x['attempts']==1 or not x['trace'][1][0]:
        assert not any(x['first'])
    if m.startswith('FM'):
        a=x['draws']
        assert len(set(a))==len(a)==x['attempts']
        assert x['used']==(a if m=='FM' else [a[0]]*len(a))
    return x


def worker(s,m,shard):
    assert s in SEEDS and m in NAMES and shard in (0,1)
    assert meta()==json.loads((D/'manifest.json').read_text())
    obj=policy_trace(s,'FM' if m=='FMHold1' else m)
    with Policy(obj).install():
        for i in range(shard,len(CASES),2):
            if halted():raise SystemExit(8)
            dest=path(s,m,i)
            if dest.exists():
                checked(json.loads(dest.read_text()),s,m,i)
                continue
            split,key,trial=CASES[i]
            obj.trace=[]
            obj.base.choices=[]
            sensor=Sensor()
            schedule=Schedule(1 if m=='FMHold1' else 21)
            capture=io.StringIO()
            with patch.object(R,'adapt_from_history',sensor), patch.object(door_student,'torch',schedule), patch.object(R,"print",partial(print,file=capture),create=True):
                y=run(None,key,ES+i)
            assert sensor.calls==y['attempts'] and len(sensor.cache)==obj.trace[-1][0]
            # Only after the trial, extract the logged diagnostic angle. Never feed it to the policy.
            log=capture.getvalue()
            print(log,end='')
            if sensor.calls>1:
                angle=float(re.search(r'^  step 1 [|] rel angle ([-.0-9]+)$',log,re.M)[1])
                assert sensor.first is not None
            else:
                angle=y['opening']
            row=dict(method=m,seed=s,split=split,obj=key,trial=trial,eval_seed=ES+i,trace=obj.trace,
                     first=sensor.first or [0.]*12,angle=angle,draws=schedule.draws,used=schedule.used,**y)
            write(dest,checked(row,s,m,i))
            print(time.strftime('%T'),m,s,i,flush=True)


def launch(job):
    args=list(map(str,job))
    with (ROOT/'logs'/('E272-'+'-'.join(args)+'.log')).open('a') as f:
        return subprocess.call([sys.executable,'-Bu',__file__,*args],stdout=f,stderr=subprocess.STDOUT)


def match(f,h):
    assert f['trace'][0]==h['trace'][0]
    assert f['first']==h['first'] and f['angle']==h['angle']
    n=min(f['attempts'],h['attempts'])
    assert f['draws'][:n]==h['draws'][:n]
    if n==1:
        assert f['attempts']==h['attempts']==1
    else:
        assert f['trace'][1][0]==h['trace'][1][0]


def gain(score,diff):
    # Same asset and training seed. Exactly one held and one fresh assignment per pair.
    i,j=np.triu_indices(5,k=1)
    return (np.sign(score[...,j]-score[...,i])*(diff[...,i]-diff[...,j])).mean(-1)/4


def interval(values,objects):
    units,count=np.unique(objects,return_counts=True)
    assert len(units)==6 and values.shape==(3,34)
    picks=np.random.default_rng(BS).integers(6,size=(30000,6))
    sums=np.array([values[:,objects==u].mean(0).sum() for u in units])
    return np.quantile(sums[picks].sum(1)/count[picks].sum(1),[.025,.975])


def decide(v,lo,hi):
    if v.mean()>=.02 and lo>0 and v.mean(1).min()>0:
        return 'candidate discriminative power of the public response'
    if hi<.02:
        return 'stop the claim of a +2%p gain from public-response discrimination'
    return 'on hold'


def assess(rows):
    idx={(x['method'],x['seed'],x['eval_seed']-ES):x for x in rows}
    assert len(idx)==4140
    lines=['[mixed · includes heuristic] all arms. The diagnostics below are success-rate differences versus random assignment within a pair. Order of training seeds 42·43·44.']
    for sp in ['ID','OOD']:
        assets=sorted({key for split,key,t in CASES if split==sp})
        obj=np.array([key.split('_')[0] for key in assets])
        shape=(3,len(assets),5)
        signal,angle,diff=[np.full(shape,np.nan) for _ in range(3)]
        for l,s in enumerate(SEEDS):
            for i,(split,key,t) in enumerate(CASES):
                if split!=sp:continue
                f,h=idx['FM',s,i],idx['FMHold1',s,i]
                match(f,h)
                at=l,assets.index(key),t
                assert np.isnan(signal[at])
                signal[at]=np.linalg.norm(f['first'][:6])/10
                angle[at]=f['angle']
                diff[at]=int(f['success'])-int(h['success'])
        assert np.isfinite(signal).all()
        lines+=['',f'### {sp} · Response rank diagnostic']
        for label,score in [('public RMS',signal),('[ground-truth reference] positive opening rate',(angle>0).astype(float))]:
            v=gain(score,diff)
            tag=''
            if sp=='OOD' and label=='public RMS':
                lo,hi=interval(v,obj)
                verdict=decide(v,lo,hi)
                tag=f' [{100*lo:+.2f}, {100*hi:+.2f}]'
            lines.append(f'- {label} {100*v.mean():+.2f}%p{tag}, by seed '+', '.join(f'{100*a:+.2f}' for a in v.mean(1))+'%p')
            lines.append('  - by source object '+', '.join(f'{u} {100*v[:,obj==u].mean():+.2f}%p' for u in np.unique(obj)))
        for tag,mask in [('0 or below',angle<=0),('positive',angle>0)]:
            z=diff[mask]
            lines.append(f'- [ground-truth reference] first opening rate {tag} {len(z)} cases, success only with FM {(z>0).sum()} cases, success only with fixed {(z<0).sum()} cases')
    return verdict,lines


def finish():
    assert not halted() and json.loads((D/'manifest.json').read_text())==meta()
    assert len(list(RAW.glob('*.json')))==4140
    rows=[];arrays={};entries=[]
    for s,m in JOBS:
        rr=[checked(json.loads(path(s,m,i).read_text()),s,m,i) for i in range(len(CASES))]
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
        conf,_=package('E272','Door first reaction','ASTEROID',m,s,metrics,environment='AmbiguousDoor',K=1,H=20,eval_seed=ES,history='all contacted transitions, within trial',ID_assets=12,OOD_assets=34,trials=5)
        conf['config'].update(comparison_suite='door272',comparison_variable='first_reaction_rank',source='new',training_budget='E235 frozen, zero new updates')
        conf['job_type']='eval'
        entries.append((conf,metrics))
    def stat(m,sp='OOD',k=0):
        return np.stack([arrays[s,m,sp][k] for s in SEEDS])
    assert len(rows)==4140 and len(entries)==18
    verdict,contrasts=assess(rows)
    rules=(D/'registered.md').read_text().split('## Fixed conditions')[1].split('## Pre-registered verdict')[0].strip()
    notes=[rules,'Existing objects and training seeds reused, new evaluation randomness. 30000 paired resamples over the 6 OOD source objects, two-sided 95% interval. Training-seed uncertainty not reflected. Object extrapolation and real deployment gain [unverified].']
    lines=['# E272 · Relative value of the first public response and resampling','',f'**{verdict}**','',*contrasts,'','[All attempts and contrasts by seed](E272/episodes.md) · [Per-trial data](../raw/E272-trials.json)','',*notes]
    details=['# E272 · Cumulative success rate by attempt','',*notes]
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
    raw=ROOT/'raw/E272-trials.json'
    write(raw,rows);write(D/'entries.json',entries)
    (D/'episodes.md').write_text('\n'.join(details)+'\n')
    report('E272',lines,verdict,[raw],lambda:entries)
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
                jobs={pool.submit(launch,j):j for j in itertools.product(SEEDS,NAMES,range(2))}
                while True:
                    pending=[f for f in jobs if not f.done()]
                    bad=[jobs[f] for f in jobs if f.done() and f.result()!=0]
                    count=len(list(RAW.glob('*.json')))
                    status=f'{count}/4140 newly saved, in progress {len(pending)}, abnormal exits {bad}'
                    log(status)
                    (D/'status.md').write_text('# E272\n\n'+time.strftime('%F %T KST')+' · '+status+'\n\n[Design](registered.md)\n')
                    if not pending:break
                    cf.wait(pending,timeout=30)
            if halted():raise SystemExit(8)
            assert not bad
            finish()
        try:subprocess.run([sys.executable,__file__,'sync'],check=True,timeout=120)
        except Exception:traceback.print_exc()
        if halted():raise SystemExit(8)
        from finalize import finalize
        finalize('E272','E272')
        log('Report publication complete')


if __name__=='__main__':
    if halted():raise SystemExit(8)
    if sys.argv[1]=='register':
        assert not (D/'manifest.json').exists()
        assert (D/'registered.md').read_bytes()==(REPO/'research/protocols/20261222_door_response_rank.md').read_bytes()
        write(D/'manifest.json',meta())
    elif sys.argv[1]=='sync':sync()
    elif sys.argv[1]=='pipeline':pipeline()
    else:worker(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
