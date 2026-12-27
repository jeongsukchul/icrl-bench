"""Recompute paired comparisons from saved arrays, with fixed cross-fitted readers."""
from functools import lru_cache
import csv
import numpy as np
from e42 import OUT, BASE, METHODS, GRID, R, hashlib, read_nav
from shape_publish import ROOT, report, package


def groups(ids):
    l,shift,b,w,k=ids.T
    yield 'All',k>0
    for name,v in zip(('ID','Out06','Out12','In06','In12'),range(5)):
        yield name,(k>0)&(shift==v)
    yield 'Outer',(k>0)&np.isin(shift,[1,2])
    yield 'Inner',(k>0)&np.isin(shift,[3,4])
    for i,name in enumerate(('GMM16','FM+')):
        yield name,(k>0)&(b==i)
    for level in (2,4,8):
        yield f'M{level}',(k>0)&(l==level)
    for length in range(5):
        yield f'k{length*2}',k==length


def average(ids,v):
    # Prefix-weighted in each cell, equally weighted over behavior and level.
    return np.mean([v[(ids[:,0]==l)&(ids[:,2]==b)].mean(0)
                    for l in np.unique(ids[:,0]) for b in np.unique(ids[:,2])],0)


def boot(ids,v):
    rng=np.random.default_rng(4219)
    weights=rng.multinomial(1024,np.full(1024,1/1024),2000).astype(float)
    res=[]
    for l in (2,4,8):
        for b in range(2):
            ok=(ids[:,0]==l)&(ids[:,2]==b)
            w=ids[ok,3]
            a=np.stack([np.bincount(w,weights=y,minlength=1024) for y in v[ok].T],1)
            n=np.bincount(w,minlength=1024)
            res.append((weights@a)/(weights@n)[:,None])
    samples=np.mean(res,0)
    return np.quantile(np.c_[samples[:,0,None]-samples[:,1:3],samples[:,4]-samples[:,3]],[.025,.975],axis=0)


@lru_cache(None)
def analyze():
    with np.load(OUT) as f:
        assert tuple(f['methods'])==METHODS and np.array_equal(f['grid'],GRID)
        truth=f['truth']
        for path,sha in zip(f['inputs'],f['sha256']):
            assert hashlib.sha256((BASE/path).read_bytes()).hexdigest()==sha
        checks={k:f[k] for k in f.files if k.startswith(('alc_','dark_'))}
        tables=[]
        err=[]
        zeros=0
        for l in (2,4,8):
            ids,obs,inv,tru=read_nav(l)
            s,b,w,k=ids.T
            np.testing.assert_array_equal(truth,tru)
            np.testing.assert_array_equal(obs,f[f'obs{l}'])
            res=[np.c_[np.full(len(ids),l),ids]]
            for seed in (421,422):
                def get(key): return f[f'L{l}_{seed}_{key}']
                assert np.array_equal(ids,get('ids')) and np.array_equal(inv,get('inv'))
                assert np.all((w<512)!=(w[get('near')]<512))
                q,choices=get('q')[inv],get('choices')
                assert np.all(choices[...,0]!=choices[...,1])
                assert np.all(q>=0) and q.sum(-1).max()<=1+1e-12
                for method,dist in enumerate((q,get('gauss')[inv],get('proxy'))):
                    assert dist.min()>=-1.e-12 and dist.max()<=1+1e-6
                    picked=np.take_along_axis(dist,choices[:,:,method],-1)
                    np.testing.assert_allclose(picked,np.sort(dist,axis=-1)[...,-1:-3:-1])
                count=get('draw')
                for j,n in enumerate((1,16)):
                    values=(count[:,:,:n,None]==np.arange(25)).sum(-2)[inv]
                    np.testing.assert_array_equal(np.take_along_axis(values,choices[:,:,j+3],-1),
                                                  np.sort(values,axis=-1)[...,-1:-3:-1])
                centers=GRID[np.arange(2)[None,:,None,None],choices]
                hit=((centers-truth[s,w,None,None,None])**2).sum(-1)<R*R
                reward=hit@[1.,.5]
                np.testing.assert_array_equal(reward,get('reward'))
                expected=np.take_along_axis(q[:,:,None],choices,-1)@[1.,.5]
                np.testing.assert_allclose(expected,get('expected'))
                assert (expected[:,:,:1]+1e-12>=expected).all()
                err.append(float(get('gauss_error')))
                zeros+=int((get('mass')==0).sum())
                if seed==421:
                    res += [reward,hit[:,0,:,0],expected[:,0],get('distance'),get('regret')[:,0]]
                else:
                    res.append(reward[:,0])
            tables.append(res)
    ids,reward,immediate,expected,distance,regret,repeat=[np.concatenate(x) for x in zip(*tables)]
    records={}
    v=reward[:,0]
    for key,ok in groups(ids):
        records[key]=dict(count=int(ok.sum()),worlds=len(np.unique(ids[ok,3])),
                          **{name:average(ids[ok],a[ok]) for name,a in
                             [('hit2',v),('hit1',immediate),('expected',expected),
                              ('alt',reward[:,1]),('repeat',repeat)]})
    ok=ids[:,-1]>0
    ci=boot(ids[ok],v[ok])
    def diff(field='hit2',key='All'):
        a=records[key][field]
        return a[0]-a[1:3]
    rep=np.abs(diff('repeat')-diff())
    close=ok&(distance<=np.quantile(distance[ok],.1))
    pairs=(int(close.sum()),distance[close].max(),(regret[close]>1.e-10).mean(),regret[close].mean())
    structural=checks['dark_error'].max()<1e-10 and checks['dark_regret'].mean()<=.005
    good=structural and not zeros and max(rep)<=.003 and (ROOT/'reports/E43.md').exists()
    passing=good and np.all(diff()>=.02) and np.all(ci[0,:2]>0) and np.all(diff('alt')>0)
    passing=passing and all(np.all(diff(key=key)>0) for key in ('Outer','Inner','GMM16','FM+'))
    passing=passing and records['All']['hit2'][4]>records['All']['hit2'][3]
    verdict='C design review' if passing else ('expansion of current task rejected' if good and np.any(ci[1,:2]<.02) else 'inconclusive · on hold')
    return records,ci,checks,rep,pairs,max(err),zeros,verdict


def jobs42():
    rec,ci,checks,rep,pairs,err,zeros,verdict=analyze()
    for i,m in enumerate(METHODS):
        rows=[]
        for k in range(0,9,2):
            row=dict(prefix=k)
            for name in ('hit1','hit2','expected','alt','repeat'):
                row[name]=float(rec[f'k{k}'][name][i])
                for group in ('All','ID','Outer','Inner'):
                    row[f'{group}/{name}']=float(rec[group][name][i])
            rows.append(row)
        yield package('E42','Distribution shape','Gaussian',m,42,rows,
                      eval_seeds=list(range(101,109)),sobol=[421,422],bootstrap=4219,
                      task='NavSets',draw_seed=4200,history='pre-first-hit',worlds=1024)


def generate():
    rec,ci,c,rep,pairs,err,zeros,verdict=analyze()
    def row(k,v):
        return f'|{k}|'+''.join(f'{100*a:.3f}|' for a in v)
    v=rec['All']['hit2']
    lines=[f'# E42 · Decision value of the distribution shape · {verdict}','','Hit rate (%) of two searches with the pre-success history held fixed, in the existing 2D search. After a hit the same action is repeated. Before the first attempt (k=0) is excluded from the primary metric.',
           '', '|Condition|'+'|'.join(METHODS)+'|','|---|'+ '---:|'*5]
    lines.extend(row(k,r['hit2']) for k,r in rec.items())
    lines += [row(k,rec['All'][k]) for k in ('hit1','expected','alt','repeat')]
    lines += ['',f"{rec['All']['count']:,} histories with k≥2 across all conditions. Evaluation 101–108 × 128 worlds, per world ID · outer +.06/+.12 · inner −.06/−.12. The behavior sources are the FM+ and GMM16 set of training seed 42. Combinations of 2/4/8 direction candidates and the 2 behavior sources are weighted equally. History kept up to the first 8 episodes at the existing K=40, H=1. No new policy training or rollouts, and no safety cost.",
              '', 'hit1 is the first-choice hit, expected is the numerical posterior expected hit, alt is an auxiliary grid, and repeat is an independent integration. Draw uses the disc frequencies of samples drawn from the same distribution. The mean of sample coordinates is not used.',
              '', '## Same-world differences and 95% intervals (%p)','']
    for i,(a,b) in enumerate(((0,1),(0,2),(4,3))):
        lines.append(f'- {METHODS[a]} − {METHODS[b]} {100*(v[a]-v[b]):+.3f} [{100*ci[0,i]:+.3f}, {100*ci[1,i]:+.3f}]')
    lines+=['',f'Change in the primary gap across numerical-integration repeats {100*rep[0]:.3f}, {100*rep[1]:.3f}%p. {zeros} empty support sets. Maximum absolute difference on check samples between 48- and 96-point Gaussian integration {err:.3g}.',
            '', f'In the bottom 10% of nearest moment distances ({pairs[0]} cases, standardized distance ≤{pairs[1]:.5f}, ties included), the fraction with positive expected loss when using the first action of the neighbor is {100*pairs[2]:.3f}%, mean loss {100*pairs[3]:.4f}%p.',
            '', '## Structural check','',f"Controlled DarkPoint maps, 160 each for ID and OOD (2026121791–95), 15 subsets each. Maximum direction-probability reconstruction error {c['dark_error'].max():.3g}, sign KNN16 direction regret {100*c['dark_regret'].mean():.5f}%p. This checks goal coordinates only.",
            '',f"Alchemy 48 rules, 2,425 uniform beliefs. Feature ranks with first order, including second order, and including immediate reward {c['alc_ranks'].tolist()}.",
            '', '|Input|Groups distinguished|1-step expected reward|2-step summed expected reward|','|---|---:|---:|---:|']
    counts=[2425]+[len(np.unique(g)) for g in c['alc_groups']]
    for label,n,vals in zip(('Full','1st order','1st+2nd order'),counts,c['alc_values']):
        lines.append(f'|{label}|{n}|{vals[:,0].mean():.6f}|{vals[:,1].mean():.6f}|')
    lines+=['',f"Number of distinct beliefs in the original histories for ID and order OOD respectively {[len(np.unique(v)) for v in c['alc_seen']]}. Evaluation 2026121665, 32 orders × 48 rules, K=10, H=2, history kept across episodes. The table above is a uniform enumeration separate from the original policy Return. The next stone axis was disclosed to both sides.",
            '', '## Scope of interpretation','', 'Limited to the 25 discs in 2D. KNN is a comparison that regresses the true disc mass from moments alone. It needs numerical-integration labels for the training half. The 2,000-draw world bootstrap is conditional on the fixed readout and behavior sources and does not include readout retraining or training-seed variation. Full is the optimal choice under the mixture prior. It is not the per-move optimum or a choice that knows the actual goal. No verdict is given on models that read only the public history or on the ranking of the trained FM.',
            '', 'W&B x-axis prefix, y-axis hit2, hit1, expected. Metrics with the same name under All, ID, Outer, Inner are aggregate constants. [All breakdown tables](E42/breakdown.csv) · [Check arrays](../raw/E42-42.npz)']
    with (ROOT/'reports/E42/breakdown.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['group','n','worlds','method','hit1','hit2','expected','alt','repeat'])
        for name,r in rec.items():
            for i,m in enumerate(METHODS):
                w.writerow([name,r['count'],r['worlds'],m]+[r[k][i] for k in ('hit1','hit2','expected','alt','repeat')])
    report('E42',lines,verdict,[OUT],jobs42)


if __name__=='__main__':
    generate()
