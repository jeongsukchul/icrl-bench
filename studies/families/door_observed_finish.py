"""E256 paired verification, local-only tracking and publication."""
from door_observed import *
from shape_publish import package,report
import traceback
def checked(s,name,i):
    x=json.loads(path(s,name,i).read_text())
    assert (x['method'],x['seed'],x['eval_seed'])==(name,s,ES+i)
    assert (x['split'],x['obj'],x['trial'])==CASES[i]
    assert 0<=x['contacts']<=x['attempts']<=20 and len(x['trace'])==x['attempts']
    assert np.isfinite(x['opening']) and x['success']==(x['opening']>.9)
    assert x['success'] or x['attempts']==20
    assert x['trace'][0][0]==0
    for j,(n,k,b) in enumerate(x['trace']):
        assert 0<=n<=j and len(k)==64
        if name.startswith('FM'):
            assert b in range(4)
            if n==0 or name=='FM':assert b==0
    return x
def paired(d):
    g=np.array([k.split('_')[0] for sp,k,t in CASES if sp=='OOD'])
    units=np.unique(g)
    assert len(units)==6 and d.shape==(3,170)
    sums=np.array([d[:,g==u].sum() for u in units])
    den=np.array([3*(g==u).sum() for u in units])
    ix=np.random.default_rng(ES).integers(0,6,(10000,6))
    lo,hi=np.quantile(sums[ix].sum(1)/den[ix].sum(1),[.025,.975])
    passed=d.mean()>=.05 and lo>0 and d.mean(1).min()>0
    result=f'{d.mean()*100:+.2f}%p [{lo*100:+.2f}, {hi*100:+.2f}], by seed '+', '.join(f'{x*100:+.2f}' for x in d.mean(1))+'%p'
    return passed,hi<.05,result
def decide(rep,main):
    if rep[1]:return 'stop the claim of a 5%p improvement over the first sample'
    if rep[0] and main[1]:return 'stop the claim of an extra 5%p gain from the point-cloud proxy'
    if rep[0] and main[0]:return 'candidate scoring contribution of the point-cloud proxy'
    return 'on hold'
def finish():
    assert not halted() and json.loads((D/'manifest.json').read_text())==meta()
    assert len(list(RAW.glob('*.json')))==3450
    rows=[];arrays={};entries=[];first={}
    for s,m in JOBS:
        rr=[checked(s,m,i) for i in range(len(CASES))]
        if m.startswith('FM'):
            hashes=[r['trace'][0][1] for r in rr]
            assert first.setdefault(s,hashes)==hashes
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
        conf,_=package('E256','Door observed','ASTEROID',m,s,metrics,environment='AmbiguousDoor',K=1,H=20,eval_seed=ES,history='all contacted transitions, within trial',ID_assets=12,OOD_assets=34,trials=5)
        conf['config'].update(comparison_suite='door256',comparison_variable='observed_cloud_score',training_budget='E235 frozen, zero new updates')
        conf['job_type']='eval'
        entries.append((conf,metrics))
    def stat(m,sp='OOD',k=0):
        return np.stack([arrays[s,m,sp][k] for s in SEEDS])
    rep,main=[paired((stat('FMVerify')-stat(m))[:,:,-1]) for m in ('FM','FMZero')]
    verdict=decide(rep,main)
    notes=['[Design and full hand-written rules](E256/registered.md)', '[mixed · includes heuristic] all arms. [heuristic] At inference: 1200-point coordinate statistics, Fourier features, past action and displacement statistics. [ground-truth reference] Target link segmentation in the executor. [heuristic] At inference, the difference between each point of the previous point cloud and its nearest point in the first point cloud observed after contact is summarized and fed to both the generator and the scoring. Joint-based flow is not passed to the policy.',
      '[heuristic] Nearest-surface-point correction at execution, using the whole surface when there are no target points. [heuristic] Every time the gripper is reset, approaches from 0.2m, attaches by suction, then pulls along the normalized direction at speed 0.4 for 100 ticks.',
      '[heuristic] FM is the first of 4 samples. [heuristic] FMVerify takes the minimum mean squared error between the point-cloud displacement proxy of past contacts and the prediction, and FMZero feeds 0 instead of the observation to the scoring only and takes the minimum mean squared predicted displacement. [heuristic] Ties go to the first minimum. With an empty history the same first action was checked. The generator keeps the point-cloud feedback. Different paths are possible after branching.',
      '[heuristic · training only] E235 maximum-displacement-point expert demonstrations, at most 7 labels on the first pass. [ground-truth reference] Joint transform maps. DPT was trained on the expert history, ASTEROID on two rounds of Student re-collection, and FM on the ASTEROID data. Everything was frozen this time.',
      'Training seeds 42·43·44, evaluation 2026125240–2026125469. ID 12×5, OOD 34×5. K1 H20. Contact history is kept within a trial and reset between trials. Success means more than 90% opening, and contact failures also count as attempts. Return·Cost·budget·violation rate are undefined.',
      '95% interval from 10000 paired resamples over the 6 source objects. The same objects and checkpoints were reused and training-seed uncertainty is not reflected in the interval. Object extrapolation and an FM-specific effect are unverified.']
    lines=['# E256 · Ambiguous Door point-cloud displacement scoring','',f'**{verdict}**','',f'OOD primary contrast FMVerify − FMZero {main[2]}',f'OOD preceding FMVerify − FM {rep[2]}','[All attempts and contrasts by seed](E256/episodes.md) · [Per-trial data](../raw/E256-trials.json)','',*notes]
    details=['# E256 · Cumulative success rate by attempt','',*notes]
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
    raw=ROOT/'raw/E256-trials.json'
    write(raw,rows);write(D/'entries.json',entries)
    (D/'episodes.md').write_text('\n'.join(details)+'\n')
    report('E256',lines,verdict,[raw],lambda:entries)
    log('check '+verdict+' · primary contrast '+main[2]+' · preceding '+rep[2])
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
        finalize('E256','E256')
        log('Report publication complete')
