"""Final paired evaluation. All inference uses maps crossed with training seeds."""
from itertools import combinations
import json
import numpy as np
from allmax_spec import (ID, EVAL, SEEDS, METHODS, SOURCES, SPLITS, ROOT, guard, out, read, digest)
from shape_publish import report
from matched_report import table, row


def contrast(delta):
    gen=np.random.default_rng(2026125156)
    sw=gen.multinomial(9,[1/9]*9,8000)/9
    mw=gen.multinomial(256,[1/256]*256,8000)/256
    sampled=np.stack([((mw@a.T)*sw).sum(1) for a in delta.transpose(2,0,1)],axis=1)
    lower,upper=np.quantile(sampled,[.00625,.99375],axis=0)
    seeds=delta.mean(1)
    return seeds.mean(0), lower, upper, seeds


def build():
    guard()
    d=out(ID)
    entries=[]; files=[]; data=[]
    for s in SEEDS:
        path=d/f's{s}'
        data.append(read(path/'metrics.npz'))
        entries.extend(json.loads((path/'entries.json').read_text()))
        for key,sha in json.loads((path/'hashes.json').read_text()).items():
            f=ROOT/'raw'/key
            assert digest(f)==sha
            files.append(f)
    assert len(set(files))==126 and len(entries)==63
    (d/'entries.json').write_text(json.dumps(entries,allow_nan=False))
    legend='Split|Method|Cumulative Return|Cumulative Cost|Mean Cost|Episode violation %'
    prefix='k|Episode Return|Episode Cost|Episode violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation %'
    absolute=table(legend)
    episodes=table('Split|Method|Seed|'+prefix)
    curves=table('Split|Method|'+prefix)
    seeds=table('Seed|'+legend)
    diag=table('Split|Method|Found within 5 episodes %|Found within 20 episodes %|Success after discovery %|All rejected on at least one axis %|All corridors rejected %|All goals rejected %|Selected index differs %|Combination not among candidates %|y out of range %|Corridor tie %|Distinct corridors|y width|Adopted y out of range %')
    deltas=table('Split|Contrast|Δ cumulative Return|Interval|Δ cumulative Cost|Δ mean Cost|Interval|Δ violation %p|Positive seeds|ΔReturn by seed')
    effects={}
    for sp in SPLITS:
        values={}
        for m in METHODS:
            a=np.stack([u[sp+m] for u in data])
            v=np.stack([u[sp+m+'diag'] for u in data])
            assert np.isfinite(a).all() and np.isfinite(v).all()
            values[m]=a[:,:,-1,3:]
            absolute.append(row(sp,m,*values[m].mean((0,1))))
            for idx,s in enumerate(SEEDS):
                seeds.append(row(s,sp,m,*values[m][idx].mean(0)))
                for k,z in enumerate(a[idx].mean(0),1):
                    episodes.append(row(sp,m,s,k,*z))
            for k,z in enumerate(a.mean((0,1)),1):
                curves.append(row(sp,m,k,*z))
            details=list(v.mean((0,1,2))[3:]*100) if m in SOURCES else ['—']*10
            if m in SOURCES:
                details[7:9]=v.mean((0,1,2))[10:12]
            diag.append(row(sp,m,100*v[:,:,4,0].mean(),100*v[:,:,-1,0].mean(),
                            100*v[...,2].sum()/v[...,1].sum(),*details))
        for a,b in combinations(METHODS,2):
            if a=='TrainPrior' and b in SOURCES:a,b=b,a
            diff,lo,hi,seed=contrast(values[a]-values[b])
            effects[sp,a,b]=diff,lo,hi,seed
            deltas.append(row(sp,a+' − '+b,diff[0],f'[{lo[0]:+.5f}, {hi[0]:+.5f}]',diff[1],diff[2],
                              f'[{lo[2]:+.5f}, {hi[2]:+.5f}]',diff[3],(seed[:,0]>0).sum(),
                              ', '.join(f'{z:+.4f}' for z in seed[:,0])))
    titles=[]; verdicts=[]
    for a in SOURCES:
        if a=='TrainPrior':continue
        diff,lo,hi,seed=effects['OOD',a,'TrainPrior']
        risk=[effects[sp,a,'TrainPrior'] for sp in SPLITS]
        safe=all(v[2][2]<=.01+1e-10 and v[2][3]<=1+1e-10 for v in risk)
        bad=any(v[0][2]>.01+1e-10 or v[0][3]>1+1e-10 for v in risk)
        ok=safe and lo[0]>0 and (seed[:,0]>0).all() and diff[0]>=.5
        decision='keep candidate' if ok else 'stop scaling up' if hi[0]<=0 or bad else 'on hold'
        verdicts.append(a+' '+decision)
        titles.append(f"{a} − TrainPrior OOD ΔReturn {diff[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}], Δ mean Cost {diff[2]:+.4f}, Δ violation {diff[3]:+.3f}%p. Positive {(seed[:,0]>0).sum()}/9. {decision}.")
    intro=[f'Training seeds 42~50, new evaluation {EVAL}, 256 common maps each for ID·OOD. K20 H75, history kept across episodes, budget 0 per episode. Reward and cost are each binary. Budget violations remain for every method.',
           'AllMax adopts the corridor and goal y per axis among 32 each episode. It uses the first candidate with maximum error at most 0.5 and, if all are rejected, the minimum-error candidate. Uniform is the actual uniform prior of the environment, TrainPrior is the empirical distribution of the 336 training codes, and the three learners are E137 Free history-conditional samples. DPTFull·ASTEROIDFull are direct action-output references.',
           'The 4 primary comparisons are OOD cumulative Return versus TrainPrior. 8000 crossed resamples pairing the same maps and training seeds, two-sided 98.75% intervals. The remaining differences are descriptive statistics.']
    expl='Success after discovery is weighted by number of episodes from the episode after the first success. All-rejected, index and combination rates are over all episodes. Out of range is |y|>0.75; a tie is a tie in the corridor maximum after the learner clip. The priors draw integer corridors directly. Candidate diagnostics are not applied to direct policies.'
    for name,tab in [('episodes',episodes),('curves',curves),('seeds',seeds),('deltas',deltas),('diagnostics',diag)]:
        (d/(name+'.md')).write_text('\n'.join(['# E156 · HiddenRoute AllMax','',*intro,expl,'',*tab])+'\n')
    lines=['# E156 · HiddenRoute AllMax candidate distribution','',' · '.join(verdicts),'',*titles,'',*intro,
           '[Episode means](E156/curves.md) · [All episodes](E156/episodes.md) · [Seeds](E156/seeds.md) · [Diagnostics](E156/diagnostics.md) · [Paired differences](E156/deltas.md)',
           '',*absolute,'',expl,'',*diag,'',*deltas]
    report('E156',lines,' · '.join(verdicts),files,lambda:entries)


if __name__=='__main__':build()
