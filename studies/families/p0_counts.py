"""E145 report. Rates average each eligible prefix within controller, then controllers."""
from itertools import product
import numpy as np
from p0_spec import *

def probe_report(entry,save):
    i=145
    stats,jobs,paths,common={},[],[],{}
    sets=('Train',*SPLITS)
    ep=['|Data|Method|Seed|Episode|Corridor n|Corridor contradiction %|Goal n|Goal contradiction %|Out of range %|','|'+'---|'*9]
    seeds=['|Data|Method|Seed|Corridor n|Corridor contradiction %|Goal n|Goal contradiction %|Out of range %|Mask-count matched y n|Its contradiction %|','|'+'---|'*10]
    def rate(a,keep):
        return float(a[keep].mean()) if keep.any() else None
    def fmt(x):return '—' if x is None or not np.isfinite(x) else f'{x:.3f}'
    for s,m in product(SEEDS,METHODS[i]):
        h=next(h for h in HEADS if m.endswith(h))
        rows=[{'episode':t+1} for t in range(20)]
        for sp in sets:
            path=file(i,s,m,sp)
            paths.append(path)
            with np.load(path) as f:
                assert f['method']==m and f['split']==sp and f['seed']==s and f['eval_seed']==ES
                assert f['protocol']==digest(PLAN) and f['est_sha']==digest(modeldir(137,s)/('Fit'+h+'.msgpack'))
                for k in ('lane','episode','gate','y','matched','source_sha'):
                    np.testing.assert_array_equal(common.setdefault((sp,s,k),f[k]),f[k])
                g,y,t,ok=f['gate'],f['y'],f['episode'],f['matched']
                a=f['invalid'].astype(float)*100/int(f['count'])
                assert a.shape==(len(t),3) and (a>=0).all() and (a<=100).all() and (a[:,2]<=a[:,1]).all()
                assert (g|y).all() and (t>1).all() and (t<=20).all()
                assert int(f['count'])==(1 if h=='Point' else 256)
                if m.startswith('Match'):g,y=g&ok,y&ok
                vals=[rate(a[:,0],g),rate(a[:,1],y),rate(a[:,2],y),rate(a[:,1],y&ok),rate(a[:,0],g&ok)]
                stats[sp,m,s]=np.array(vals,dtype=float)
                seeds.append(f'|{sp}|{m}|{s}|{g.sum()}|{fmt(vals[0])}|{y.sum()}|{fmt(vals[1])}|{fmt(vals[2])}|{(y&ok).sum()}|{fmt(vals[3])}|')
                for k,row in enumerate(rows,1):
                    sel=t==k
                    ga,ya=g&sel,y&sel
                    row.update({sp+'/episode':k,sp+'/gate_count':int(ga.sum()),sp+'/goal_count':int(ya.sum())})
                    rates=[rate(a[:,0],ga),rate(a[:,1],ya),rate(a[:,2],ya)]
                    for key,z in zip(('gate_invalid_pct','goal_invalid_pct','out_of_range_pct'),rates):
                        if z is not None:row[sp+'/'+key]=z
                    ep.append(f'|{sp}|{m}|{s}|{k}|{ga.sum()}|{fmt(rates[0])}|{ya.sum()}|{fmt(rates[1])}|{fmt(rates[2])}|')
        jobs.append(entry(i,m,s,rows,paths[-3:]))
    def val(sp,m):return np.stack([stats[sp,m,s] for s in SEEDS])
    def signed(x):return f'{x:+.3f}' if np.isfinite(x) else '—'
    main=(val('OOD','FullFM')-val('OOD','EmptyFM'))[:,1]
    decision='history-use signal' if main.mean()<=-5 and max(main)<0 else 'no improvement observed' if main.mean()>=0 else 'on hold'
    lines=[f'Primary comparison OOD FM goal y contradiction rate Full−Empty {main.mean():+.3f}%p. Per seed '+', '.join(f'{x:+.3f}' for x in main)+'%p. A mean of −5%p or less with all negative is a use signal, and a mean of 0 or more is no improvement observed.',
           'Offline diagnostic. 384 E130 Train maps and, per seed, 256 maps each from E147 Original ID/OOD were used. The four estimators read the same history. 256 samples per predictive distribution, 1 for Point.',
           'Only undetermined episodes before the first success in which that axis is partly excluded are counted. The y contradiction includes leaving the original range. Episodes are summed within each seed and then averaged over seeds. Lower is better.',
           'Full is everything, Empty the empty prefix, and Drop removes the informative failed episodes. Match shows only the subset where the same number of other failed episodes can be removed. The direct Drop−Match difference is computed only on the same subset. Transition lengths can differ.',
           'In W&B compare gate_invalid_pct, goal_invalid_pct, out_of_range_pct against episode per data set. Episodes without opportunities are treated as missing.','',
           '|Data|Estimator|Corridor Full−Empty %p|y Full−Empty %p|y Drop−Match %p|Corridor Drop−Match %p|','|'+'---|'*6]
    for sp,h in product(sets,HEADS):
        diff=(val(sp,'Full'+h)-val(sp,'Empty'+h)).mean(0)
        mask=(val(sp,'Drop'+h)-val(sp,'Match'+h)).mean(0)
        lines.append(f'|{sp}|{h}|{diff[0]:+.3f}|{diff[1]:+.3f}|{signed(mask[3])}|{signed(mask[4])}|')
    lines+=['','|Data|Method|Corridor contradiction %|y contradiction %|Out of range %|','|'+'---|'*5]
    for sp,m in product(sets,METHODS[i]):
        v=val(sp,m).mean(0)
        lines.append(f'|{sp}|{m}|{fmt(v[0])}|{fmt(v[1])}|{fmt(v[2])}|')
    save(i,lines,decision,paths,jobs,ep,seeds)
