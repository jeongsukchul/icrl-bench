"""Report every candidate budget with paired contrasts and per-episode endpoints."""
import json
from itertools import combinations
import numpy as np
from count_spec import (ID, EVAL, SEEDS, COUNTS, CELLS, SMALL, DIRECT, SOURCES, SPLITS,
                         ROOT, DARK, ENV, SCENE, guard, out, read, digest, name)
from shape_publish import report
from matched_report import table, row

D = out(ID)
NS=len(SEEDS)
INTRO=[f'Evaluation {EVAL}, training seeds 42~{SEEDS[-1]}. 256 common maps each for ID·OOD, K20 H75. History kept between episodes, budget restored per episode. All policies were rolled out independently on new maps.',
       ('DarkPoint budget 10~50. An episode whose cost sum exceeds the budget is counted as a violation. Reward and hazard contact are checked per goal and hazard bundle. Only the common event model was newly trained.' if DARK else 'HiddenRoute episode budget 0. Mean Cost and episode violation rate differ only in scale. All E157 models were fixed. The corridor and the goal are selected separately.'),
       'On each axis, the first candidate whose maximum error is at most 0.5 is used. If all are eliminated, the minimum-error candidate is used. N1 cannot change the selection through scoring. The first N of the common random numbers are used, and after the histories diverge the candidates from the learned distribution may also differ.',
         'The main comparison is the OOD cumulative Return of the within-map·seed mean of N2·4·8 minus the same-budget TrainPrior. Two-sided 98.75% intervals for each of the 4 contrasts, from an 8000-resample bootstrap that cross-resamples maps and training seeds. Other differences are descriptive statistics.']
COLS='Split|Method|N|Cumulative Return|Cumulative Cost|Mean Cost|Episode violation %'


def inputs():
    entries=[]; paths=[]; values=[]
    for s in SEEDS:
        folder=D/f's{s}'
        values.append(read(folder/'metrics.npz'))
        entries.extend(json.loads((folder/'entries.json').read_text()))
        for key,sha in json.loads((folder/'hashes.json').read_text()).items():
            path=ROOT/'raw'/key
            assert digest(path)==sha
            paths.append(path)
    assert len(paths)==len(set(paths))==NS*74 and len(entries)==NS*37
    if DARK:entries.extend(json.loads((D/f"fit{s}.json").read_text()) for s in SEEDS)
    for sp in SPLITS:
        for f in values:
            for key in SCENE:
                np.testing.assert_array_equal(f[sp+key],values[0][sp+key])
    (D/'entries.json').write_text(json.dumps(entries,allow_nan=False))
    return values,entries,paths


def paired_bootstrap(raw):
    # Same random seed and map multiplicities for all budgets and sources.
    rng=np.random.default_rng(2026125000+ID)
    sw=rng.multinomial(NS,[1/NS]*NS,8000)/NS
    mw=rng.multinomial(256,[1/256]*256,8000)/256.
    weights=(sw[:,:,None]*mw[:,None,:]).reshape(8000,-1)
    x=np.stack(list(raw.values()),axis=2)
    boots=(weights@x.reshape(NS*256,-1)).reshape(8000,len(raw),4)
    return {k:(x[:,:,i].mean(1),boots[:,i]) for i,k in enumerate(raw)}


def build():
    guard()
    data,entries,paths=inputs()
    prefix='k|Episode Return|Episode Cost|Episode violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %'
    curves=table('Split|Method|N|'+prefix)
    episodes=table('Split|Method|N|Seed|'+prefix)
    absolute=table(COLS); seeds=table('Seed|'+COLS); small=table(COLS)
    diag=table('Split|Method|N|Discovered within 5 episodes %|Discovered within 20 episodes %|Success after discovery %|All eliminated on at least one axis %|Corridor eliminated %|Goal eliminated %|Combination not among candidates %|Corridor count|y width')
    if DARK:diag=table('Split|Method|N|Discovered within 5 episodes %|Discovered within 20 episodes %|Success after discovery %|All eliminated on at least one bundle %|Goal eliminated %|Hazard eliminated %|Combination not among candidates %|Goal x width|Goal y width')
    metrics={}; raw={}
    for sp in SPLITS:
        for m,n in CELLS:
            key=sp+name(m,n)
            a=np.stack([u[key] for u in data])
            v=np.stack([u[key+'diag'] for u in data])
            assert np.isfinite(a).all() and np.isfinite(v).all()
            raw[key]=a[:,:,-1,3:]
            absolute.append(row(sp,m,n or '—',*raw[key].mean((0,1))))
            for si,s in enumerate(SEEDS):
                seeds.append(row(s,sp,m,n or '—',*raw[key][si].mean(0)))
                for k,b in enumerate(a[si].mean(0),1):
                    episodes.append(row(sp,m,n or '—',s,k,*b))
            avg=a.mean((0,1))
            for k,b in enumerate(avg,1):curves.append(row(sp,m,n or '—',k,*b))
            other=v.mean((0,1,2))
            info=[*(other[[3,4,5,7]]*100),*(other[8:10] if DARK else other[10:12])] if n else ['—']*6
            post=v[...,2].sum()/v[...,1].sum() if v[...,1].sum() else None
            diag.append(row(sp,m,n or '—',100*v[:,:,4,0].mean(),100*v[:,:,-1,0].mean(),
                            100*post if post is not None else '—',*info))
            metrics[key]=dict(episodes=avg.tolist(), by_seed=raw[key].mean(1).tolist(),
                              fallback=float(other[3])*100,hit=float(v[:,:,-1,0].mean())*100)
        for m in SOURCES:
            raw[sp+m+'Small']=np.mean([raw[sp+name(m,n)] for n in SMALL],axis=0)
            small.append(row(sp,m,'2·4·8',*raw[sp+m+'Small'].mean((0,1))))
    (D/'scores.json').write_text(json.dumps(metrics,allow_nan=False))
    samples=paired_bootstrap(raw)
    results={}
    deltas=table('Split|Contrast|Δcumulative Return|Interval|Δcumulative Cost|Δmean Cost|Interval|Δviolation %p|Positive seeds|ΔReturn in seed order')
    def compare(sp,label,pairs):
        signs,boots=[sum(w*samples[sp+key][j] for key,w in pairs) for j in (0,1)]
        lo,hi=np.quantile(boots,[.00625,.99375],axis=0)
        avg=signs.mean(0)
        results[sp,label]=avg,lo,hi,signs
        deltas.append(row(sp,label,avg[0],f'[{lo[0]:+.5f}, {hi[0]:+.5f}]',avg[1],avg[2],
                          f'[{lo[2]:+.5f}, {hi[2]:+.5f}]',avg[3],int((signs[:,0]>0).sum()),
                          ', '.join(f'{x:+.5f}' for x in signs[:,0])))
    for sp in SPLITS:
        for m in SOURCES:
            compare(sp,m+' small − N1',[(m+'Small',1),(name(m,1),-1)])
            if m!='TrainPrior':
                pair=[(m+'Small',1),('TrainPriorSmall',-1)]
                compare(sp,m+' small − TrainPrior small',pair)
                compare(sp,m+' relative small − large',pair+[(name(a,n),w) for n in (32,64) for a,w in [(m,-.5),('TrainPrior',.5)]])
                compare(sp,m+' small advantage − N1',pair+[(name(m,1),-1),('TrainPriorN1',1)])
        for n in COUNTS:
            for a,b in combinations(SOURCES,2):
                if a=='TrainPrior':a,b=b,a
                compare(sp,name(a,n)+' − '+name(b,n),[(name(a,n),1),(name(b,n),-1)])
            for m in SOURCES:
                ref=list(DIRECT)
                if n!=32:ref.append(name(m,32))
                if n>1 and n!=64:ref.append(name(m,n//2))
                for b in ref:
                    compare(sp,name(m,n)+' − '+b,[(name(m,n),1),(b,-1)])
    verdicts=[]; texts=[]
    for m in SOURCES:
        if m=='TrainPrior':continue
        label=m+' small − TrainPrior small'
        avg,lo,hi,signs=results['OOD',label]
        risk=[results[sp,label] for sp in SPLITS]
        safe=all(z[2][2]<=(.5 if DARK else .01)+1e-10 and z[2][3]<=1+1e-10 for z in risk)
        unsafe=any(z[0][3]>1+1e-10 for z in risk)
        ok=avg[0]>=.5 and lo[0]>0 and (signs[:,0]>0).all() and safe
        verdict=('supported candidate' if DARK else 'supported') if ok else 'stop scaling' if hi[0]<=0 or unsafe else 'on hold'
        verdicts.append(m+' '+verdict)
        texts.append(f'{label} OOD ΔReturn {avg[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}], Δmean Cost {avg[2]:+.4f}, Δviolation {avg[3]:+.3f}%p. Positive {(signs[:,0]>0).sum()}/{NS}. {verdict}.')
    desc='The success rate after discovery was computed by summing the episodes after the first success. Elimination is the fraction of episodes in which all candidates exceeded the baseline on that axis. N1 also uses its original single candidate in that case. relative small − large shows how much the difference versus TrainPrior changed between the small budgets and the N32·64 mean.'
    for key,t in [('episodes',episodes),('curves',curves),('seeds',seeds),('diagnostics',diag),('deltas',deltas),('summary',absolute)]:
        (D/(key+'.md')).write_text('\n'.join([f'# E{ID} · {ENV} AllMax N','',*INTRO,desc,'',*t])+'\n')
    lines=[f'# E{ID} · {ENV} AllMax candidate count','',' · '.join(verdicts),'',*texts,'',*INTRO,
        f'[Episode means](E{ID}/curves.md) · [All episodes](E{ID}/episodes.md) · [Seeds](E{ID}/seeds.md) · [Diagnostics](E{ID}/diagnostics.md) · [Paired comparison](E{ID}/deltas.md)',
        '','## Small-budget mean','',*small,'','## Full results','',*absolute,'',desc,'',*diag,'',*deltas]
    report(f'E{ID}',lines,' · '.join(verdicts),paths,lambda:entries)


if __name__=='__main__':build()
