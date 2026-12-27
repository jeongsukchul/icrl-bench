"""Post-hoc stopped-policy frontier. No counterfactual transition is imputed after stopping."""
import numpy as np
from length_spec import *
from commit_report import metrics
TARGET=.15
def bracket(c):
    ok=c[...,-1]>=TARGET-1e-12
    hi=np.argmax(c>=TARGET-1e-12,axis=-1)
    hi=np.where(ok,hi,c.shape[-1]-1)
    lo=np.maximum(hi-1,0)
    idx=np.arange(len(hi))
    w=np.where(ok,(TARGET-c[idx,lo])/np.maximum(c[idx,hi]-c[idx,lo],1e-12),1.)
    return lo,hi,w.clip(0,1),ok

def build():
    check(174)
    checks=json.loads((out(169)/'check.json').read_text())['sha256']
    rng=np.random.default_rng(DESIGN[174][1])
    lines=['|Split|Method|Stopping threshold b|Cumulative Return|Mean Cost|Episode violation %|Active %|Active violation %|','|---|---|---|---|---|---|---|---|']
    rows=['|Split|Method|b lower|Upper mixing rate|Mean violation %|Active %|Active violation %|Target reached|','|---|---|---|---|---|---|---|---|']
    for sp in SPLITS:
        ref={}
        weights=np.r_[np.full((1,256),1/256),rng.multinomial(256,np.full(256,1/256),4000)/256]
        samples={}
        for m in RISK:
            xs=[]
            for s in SEEDS:
                p=raw(169,s,m,sp)
                assert digest(p)==checks[p.name]
                with np.load(p) as f:
                    for key in ['world','starts','budget']:
                        np.testing.assert_array_equal(ref.setdefault(key,f[key]),f[key])
                    xs.append({a:f[a] for a in ('reward','cost','length','success','budget')})
            d={a:np.stack([x[a] for x in xs]) for a in xs[0]}
            assert np.isin(d['cost'],[0,1]).all() and not d['budget'].any()
            past=d['cost'].cumsum(-1)-d['cost']
            eligible=past[:,:,:,None]<np.arange(21)
            r=(d['reward'][:,:,:,None]*eligible).sum(2)
            c=(d['cost'][:,:,:,None]*eligible).mean(2)
            frac=eligible.mean((0,1,2))
            rc=r.mean((0,1)); cc=c.mean((0,1))
            for k in range(21):
                rate=f'{100*cc[k]/frac[k]:.2f}' if frac[k] else '—'
                lines.append(f'|{sp}|{m}|{k}|{rc[k]:.4f}|{cc[k]:.4f}|{100*cc[k]:.2f}|{100*frac[k]:.2f}|{rate}|')
            risk=weights@c.mean(0)
            rr=weights@r.mean(0)
            a,b,w,ok=bracket(risk)
            mix=lambda val: val[np.arange(len(a)),a]*(1-w)+val[np.arange(len(a)),b]*w
            np.testing.assert_allclose(mix(risk)[ok],TARGET,atol=1e-10)
            samples[m]=np.where(ok,mix(rr),np.nan)
            lo,hi,t=int(a[0]),int(b[0]),float(w[0])
            active=(1-t)*eligible[...,lo]+t*eligible[...,hi]
            rate=(active*d['cost']).mean()
            rows.append(f'|{sp}|{m}|{lo}|{t:.5f}|{100*rate:.3f}|{100*active.mean():.2f}|{100*rate/active.mean():.2f}|{"yes" if ok[0] else "not reached"}|')
            for idx,s in enumerate(SEEDS):
                stats={}
                for cap,wt in [(lo,1-t),(hi,t)]:
                    keep=eligible[idx,:,:,cap]
                    fields={key:x[idx]*keep for key,x in d.items() if key!='budget'}
                    z=metrics(dict(**fields,budget=d['budget'][idx]))
                    for key,x in z.items():stats[key]=stats.get(key,0.)+wt*x
                path=raw(174,s,m,sp)
                if not path.exists():
                    write(path,**{'metric_'+k:v for k,v in stats.items()},reward=stats['return'],cost=stats['cost'],
                          active=active[idx],cap=lo,prob=t,attained=bool(ok[0]),base_sha=checks[raw(169,s,m,sp).name],
                          protocol=digest(PLAN),seed=s,split=sp,method=m,eval_seed=DESIGN[174][1],**ref)
        delta=np.mean([samples['Write'+h] for h in DIST],axis=0)-samples['WritePoint']
        finite=np.isfinite(delta[1:])
        ci=np.nanquantile(delta[1:],[.025,.975]) if finite.any() else [0,0]
        write(out(174)/f'{sp}.json',mean=float(delta[0]) if np.isfinite(delta[0]) else None,low=float(ci[0]),
              high=float(ci[1]),valid=int(finite.sum()))
    (out(174)/'frontier.md').write_text('\n'.join(rows+['']+lines)+'\n')
if __name__=='__main__':build()
