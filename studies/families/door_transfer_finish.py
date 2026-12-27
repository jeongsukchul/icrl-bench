"""E241 paired verification, local-only tracking and publication."""
from door_transfer import *
from shape_publish import package,report
import traceback
def checked(s,name,i,original):
    x=original[s,name,ES+i] if name in REFERENCE else json.loads(path(s,name,i).read_text())
    assert (x['method'],x['seed'],x['eval_seed'])==(name,s,ES+i)
    assert (x['split'],x['obj'],x['trial'])==CASES[i]
    assert 0<=x['contacts']<=x['attempts']<=20 and len(x['trace'])==x['attempts']
    assert np.isfinite(x['opening']) and x['success']==(x['opening']>.9)
    assert x['success'] or x['attempts']==20
    assert x['trace'][0][0]==0
    for j,(n,k,b,*extras) in enumerate(x['trace']):
        assert 0<=n<=j and len(k)==64
        if name not in ('DPT','ASTEROID'):
            assert b in range(4)
            if n==0 or name in (*GENERATORS,'FM'):assert b==0
        if name not in REFERENCE:assert len(extras)==2 and all(len(h)==64 for h in extras)
    return x
def confirm(base,variant):
    assert base['trace'][0][1]==variant['trace'][0][1]
    same=True
    for l,r in zip(base['trace'],variant['trace']):
        assert l[3]==r[3]
        if same:assert l[4]==r[4]
        same=same and l[1]==r[1]
def paired(d):
    g=np.array([k.split('_')[0] for sp,k,t in CASES if sp=='OOD'])
    units=np.unique(g)
    assert len(units)==6 and d.shape==(3,170)
    sums=np.array([d[:,g==u].sum() for u in units])
    den=np.array([3*(g==u).sum() for u in units])
    ix=np.random.default_rng(ES+1).integers(0,6,(10000,6))
    lo,hi=np.quantile(sums[ix].sum(1)/den[ix].sum(1),[.00625,.99375])
    passed=d.mean()>=.05 and lo>0 and d.mean(1).min()>0
    result=f'{d.mean()*100:+.2f}%p [{lo*100:+.2f}, {hi*100:+.2f}], by seed '+', '.join(f'{x*100:+.2f}' for x in d.mean(1))+'%p'
    return passed,hi<.05,result
def decide(a,b):
    if a[0] and b[0]:return 'transfer candidate'
    if a[1] or b[1]:return 'stop scaling'
    return 'on hold'
def finish():
    assert not halted() and json.loads((D/'manifest.json').read_text())==meta()
    assert len(list(RAW.glob('*.json')))==4140
    original={(r['seed'],r['method'],r['eval_seed']):r for r in json.loads(SOURCE.read_text())}
    assert len(original)==3450
    rows=[];arrays={};entries=[];first={};baseline={}
    for s,m in itertools.product(SEEDS,ALL):
        rr=[checked(s,m,i,original) for i in range(len(CASES))]
        if m.startswith('FM'):
            hashes=[r['trace'][0][1] for r in rr]
            assert first.setdefault(s,hashes)==hashes
        elif m in GENERATORS:baseline[s,m]=rr
        elif m in NAMES:
            g=next(v for v in GENERATORS if m.startswith(v))
            for a,b in zip(baseline[s,g],rr):confirm(a,b)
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
        conf,_=package('E241','Door transfer','ASTEROID',m,s,metrics,environment='AmbiguousDoor',K=1,H=20,eval_seed=ES,history='all contacted transitions, within trial',ID_assets=12,OOD_assets=34,trials=5)
        conf['config'].update(comparison_suite='door241',comparison_variable='generator_and_score',training_budget='E235 frozen, zero new updates',source='E240' if m in REFERENCE else 'E241')
        conf['job_type']='eval'
        entries.append((conf,metrics))
    def stat(m,sp='OOD',k=0):
        return np.stack([arrays[s,m,sp][k] for s in SEEDS])
    assert len(rows)==7590 and len(entries)==33
    def score(g,suffix=''):return stat(g+suffix)[:,:,-1]
    def effect(g,rule):return score(g,'Verify')-score(g,rule)
    verdicts=[];comparisons=[]
    for g in GENERATORS:
        a,b=[paired(effect(g,r)) for r in ('','Zero')]
        result=decide(a,b)
        verdicts.append(result)
        comparisons.extend([f'### {g} · {result}',f'- OOD Verify − first sample {a[2]}',f'- OOD Verify − Zero {b[2]}',
          f"- Secondary OOD {g}Verify − FMVerify {(score(g,'Verify')-score('FM','Verify')).mean()*100:+.2f}%p",
          f"- Secondary OOD {g} − FM difference in the Verify − first sample improvement {(effect(g,'')-effect('FM','')).mean()*100:+.2f}%p",
          f"- Secondary OOD {g} − FM difference in the Verify − Zero improvement {(effect(g,'Zero')-effect('FM','Zero')).mean()*100:+.2f}%p",''])
    passes=verdicts.count('transfer candidate')
    verdict='transfer candidate for both generators' if passes==2 else 'limited transfer candidate' if passes==1 else 'stop scaling for both generators' if verdicts.count('stop scaling')==2 else 'on hold'
    notes=['[mixed · includes heuristic] all arms. [heuristic] At inference: 1200-point coordinate statistics, Fourier features, past action and displacement statistics. [ground-truth reference] Target link segmentation and point flow computed from the joint displacement.',
      '[heuristic] Nearest-surface-point correction at execution, using the whole surface when there are no target points. [heuristic] Every time the gripper is reset, approaches from 0.2m, attaches by suction, then pulls along the normalized direction at speed 0.4 for 100 ticks.',
      '[heuristic] The Gaussian·GMM4·FM base arms take the first of 4 samples. [heuristic] Verify takes the minimum mean squared error between the observed displacement of past contacts and the prediction, and [heuristic] Zero feeds 0 instead of the observation to the scoring only and takes the minimum mean squared predicted displacement. With an empty history the same first action was checked. The generator keeps the actual feedback. Different paths are possible after branching.',
      '[heuristic · training only] E235 maximum-displacement-point expert demonstrations, at most 7 labels on the first pass. [ground-truth reference] Joint transform maps. DPT was trained on the expert history, ASTEROID on two rounds of Student re-collection, and the three generators on the ASTEROID data. Everything was frozen this time.',
      'Training seeds 42·43·44, evaluation 2026125240–2026125469. ID 12×5, OOD 34×5. K1 H20. Contact history is kept within a trial and reset between trials. Success means more than 90% opening, and contact failures also count as attempts. Return·Cost·budget·violation rate are undefined.',
      '10000 paired resamples over the 6 source objects. A 98.75% interval is applied to each of the four primary contrasts. The same objects and checkpoints were reused and training-seed uncertainty is not reflected in the interval. Object extrapolation and an FM-specific effect are unverified.']
    lines=['# E241 · Ambiguous Door verifier transfer','',f'**{verdict}**','','DPT·ASTEROID and the 3 FM conditions reused the same 3450 trials of E240. Gaussian·GMM4 added 4140 trials.','',*comparisons,'[All attempts and contrasts by seed](E241/episodes.md) · [Per-trial data](../raw/E241-trials.json)','',*notes]
    details=['# E241 · Cumulative success rate by attempt','',*notes]
    for sp in ('ID','OOD'):
        lines+=['',f'## {sp}','','|Method|Success rate|Mean attempts|Final opening ratio|Δ DPT (%p)|Δ ASTEROID (%p)|','|---|---:|---:|---:|---:|---:|']
        details+=['',f'## {sp}','','|Method|Seed|Δ DPT (%p)|Δ ASTEROID (%p)|'+'|'.join(map(str,range(1,21)))+'|','|---|---|'+'---:|'*22]
        for m in ALL:
            h=stat(m,sp)
            dpt,ast=[(h-stat(b,sp))[:,:,-1].mean(1)*100 for b in ('DPT','ASTEROID')]
            lines.append(f'|{m}|{h[:,:,-1].mean():.2%}|{stat(m,sp,1).mean():.2f}|{stat(m,sp,2).mean():.3f}|{dpt.mean():+.2f}|{ast.mean():+.2f}|')
            for j,s in enumerate(SEEDS):
                details.append(f'|{m}|{s}|{dpt[j]:+.2f}|{ast[j]:+.2f}|'+'|'.join(f'{v:.2%}' for v in h[j].mean(0))+'|')
    lines+=['','In W&B, compare ID/success_by_attempt and OOD/success_by_attempt with attempt on the horizontal axis.']
    raw=ROOT/'raw/E241-trials.json'
    write(raw,rows);write(D/'entries.json',entries)
    (D/'episodes.md').write_text('\n'.join(details)+'\n')
    report('E241',lines,verdict,[raw],lambda:entries)
    log('check '+verdict+' · '+str(dict(zip(GENERATORS,verdicts))))
def sync():
    from length_finish import publish,pending
    publish([e for e in json.loads((D/'entries.json').read_text()) if pending(e)])
if __name__=='__main__':
    if sys.argv[1:]==['sync']:sync()
    else:
        finish()
        try:subprocess.run([sys.executable,__file__,'sync'],check=True,timeout=120)
        except Exception:traceback.print_exc()
        if halted():raise SystemExit(8)
        from finalize import finalize
        finalize('E241','E241')
        log('Report publication complete')
