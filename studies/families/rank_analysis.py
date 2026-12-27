"""Registered paired estimates and diagnostics for E161."""
import numpy as np
from rank_spec import ESTIMATORS,NS,SPLITS,RULES,BLOCKS,label

GROUPS={'FG':ESTIMATORS[:2],'All':ESTIMATORS}
PRIMARY=(('A','FG','NLL','AllMax'),('B','All','NLL','MinMax'),('C','All','MinMax','AllMax'))

def contrasts(raw):
    # Aggregate the matched cell before resampling the shared seed and map axes.
    for sp in SPLITS:
        for key,models in GROUPS.items():
            for rule in RULES:
                raw[sp+key+rule]=np.mean([raw[sp+label(m,n,'Valid',rule)] for m in models for n in NS],0)
    rng=np.random.default_rng(2026125161)
    sw=rng.multinomial(3,[1/3]*3,8000)/3
    mw=rng.multinomial(256,[1/256]*256,8000)/256
    weights=(sw[:,:,None]*mw[:,None,:]).reshape(8000,-1)
    x=np.stack(list(raw.values()),axis=2)
    assert x.shape==(3,256,len(raw),4)
    sim=(weights@x.reshape(768,-1)).reshape(8000,len(raw),4)
    samples={key:(x[:,:,i].mean(1),sim[:,i]) for i,key in enumerate(raw)}
    results={}
    for sp in SPLITS:
        def sub(a,b):
            seeds,boots=[samples[sp+a][i]-samples[sp+b][i] for i in (0,1)]
            lo,hi=np.quantile(boots,[1/120,119/120],0)
            results[sp,a,b]=seeds.mean(0),lo,hi,seeds
        for m in (*GROUPS,*(label(m,n,'Valid') for m,n in BLOCKS)):
            for a,b in [('NLL','AllMax'),('NLL','MinMax'),('MinMax','AllMax')]:
                sub(m+a,m+b)
        for n in NS:
            for rule in RULES:
                for i,m in enumerate(ESTIMATORS):
                    for other in ESTIMATORS[i+1:]:
                        sub(label(m,n,'Valid',rule),label(other,n,'Valid',rule))
                    for other in ('DPTFull','ASTEROIDFull'):
                        sub(label(m,n,'Valid',rule),other)
        for m in ESTIMATORS:
            for rule in RULES:sub(label(m,64,'Valid',rule),label(m,4,'Valid',rule))
    return results


def verdicts(results):
    for letter,key,a,b in PRIMARY:
        name=key+a,key+b
        avg,lo,hi,seeds=results[('OOD',)+name]
        safe=all(results[(sp,)+name][2][2]<=.5+1e-10 and results[(sp,)+name][2][3]<=1+1e-10 for sp in SPLITS)
        unsafe=any(results[(sp,)+name][0][3]>1+1e-10 for sp in SPLITS)
        ok=avg[0]>=.5 and lo[0]>0 and (seeds[:,0]>0).all() and safe
        verdict='supported candidate' if ok else 'expansion stopped' if unsafe or hi[0]<=0 else 'on hold'
        yield letter,name,verdict,safe
