"""E258 paired verification, local-only tracking and publication."""
from door_generalization import *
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
    for j,(n,k,b,*extra) in enumerate(x['trace']):
        assert 0<=n<=j and len(k)==64
        if name.startswith(GENERATORS):
            assert b in range(4)
            if n==0 or name in GENERATORS:assert b==0
            if not name.startswith('FM'):assert len(extra)==2 and all(len(v)==64 for v in extra)
    return x
def paired(d):
    g=np.array([k.split('_')[0] for sp,k,t in CASES if sp=='OOD'])
    units=np.unique(g)
    assert len(units)==6 and d.shape==(3,170)
    sums=np.array([d[:,g==u].sum() for u in units])
    den=np.array([3*(g==u).sum() for u in units])
    ix=np.random.default_rng(ES).integers(0,6,(30000,6))
    lo,hi=np.quantile(sums[ix].sum(1)/den[ix].sum(1),[.025/6,1-.025/6])
    passed=d.mean()>=.05 and lo>0 and d.mean(1).min()>0
    result=f'{d.mean()*100:+.2f}%p [{lo*100:+.2f}, {hi*100:+.2f}], by seed '+', '.join(f'{x*100:+.2f}' for x in d.mean(1))+'%p'
    return passed,hi<.05,result
def decide(contrasts):
    if all(c[0] for c in contrasts):return 'candidate support'
    if any(c[1] for c in contrasts):return 'stop the claim of a simultaneous +5%p improvement'
    return 'on hold'

def assess(stat):
    labels={}
    result=[]
    for g in GENERATORS:
        hit=stat(g+'Verify')[:,:,-1]
        diffs=[paired(hit-stat(m)[:,:,-1]) for m in (g,g+'Zero')]
        labels[g]=decide(diffs)
        beats=all(hit.mean()>stat(m)[:,:,-1].mean() for m in ('DPT','ASTEROID'))
        result += [f'### {g} · '+labels[g],
                   f'- Verify − first sample {diffs[0][2]}',
                   f'- Verify − Zero {diffs[1][2]}',
                   '- Mean higher than both direct policies' if beats else '- Practical advantage over the direct policies on hold']
    transfer=(labels['FM']=='candidate support' and any(labels[g]=='candidate support' for g in GENERATORS[1:]))
    verdict=('candidate FM replication and non-FM transfer' if transfer else 'joint support for FM replication and non-FM transfer not met')
    return verdict+' · '+' / '.join(g+' '+labels[g] for g in GENERATORS),result

def finish():
    assert not halted() and json.loads((D/'manifest.json').read_text())==meta()
    assert len(list(RAW.glob('*.json')))==7590
    rows=[];arrays={};entries=[];first={}
    for s,m in JOBS:
        rr=[checked(s,m,i) for i in range(len(CASES))]
        if m.startswith(GENERATORS):
            gen=next(g for g in GENERATORS if m.startswith(g))
            hashes=[r['trace'][0][1] for r in rr]
            assert first.setdefault((s,gen),hashes)==hashes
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
        conf,_=package('E258','Door sensor transfer','ASTEROID',m,s,metrics,environment='AmbiguousDoor',K=1,H=20,eval_seed=ES,history='all contacted transitions, within trial',ID_assets=12,OOD_assets=34,trials=5)
        conf['config'].update(comparison_suite='door258',comparison_variable='generator_and_observed_score',training_budget='E235 frozen, zero new updates')
        conf['job_type']='eval'
        entries.append((conf,metrics))
    def stat(m,sp='OOD',k=0):
        return np.stack([arrays[s,m,sp][k] for s in SEEDS])
    verdict,contrasts=assess(stat)
    rules=(D/'registered.md').read_text().split('## Fixed conditions')[1].split('## Pre-registered verdict')[0].strip()
    notes=[rules,'Existing objects and training seeds reused. 30000 paired resamples per each of the 6 source objects, two-sided 99.1667% interval. Training-seed uncertainty is not reflected. Object extrapolation and an FM-specific advantage are [unverified].']
    lines=['# E258 · Ambiguous Door observation feedback and generator transfer','',f'**{verdict}**','','[mixed · includes heuristic] all arms. Shows the OOD success-rate difference and the differences in the order of training seeds 42·43·44.',*contrasts,'','[All attempts and contrasts by seed](E258/episodes.md) · [Per-trial data](../raw/E258-trials.json)','',*notes]
    details=['# E258 · Cumulative success rate by attempt','',*notes]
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
    raw=ROOT/'raw/E258-trials.json'
    write(raw,rows);write(D/'entries.json',entries)
    (D/'episodes.md').write_text('\n'.join(details)+'\n')
    report('E258',lines,verdict,[raw],lambda:entries)
    log('check '+verdict)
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
        finalize('E258','E258')
        log('Report publication complete')
