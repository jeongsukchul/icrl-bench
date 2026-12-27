"""E121 post hoc check on all histories with a first success before episode 20."""
from route_anchor_report import load, SEEDS, SPLITS, KINDS, np, D

rows=['# E121 · additional verification of reward-channel sensitivity right after the first success','',
      'Post-hoc analysis. All tasks of each history source whose first success is within episode 19 are included. No screening by whether another policy succeeded. 8 samples are evaluated per history, but samples are not counted as independent tasks. Δ is masked − original sample MAE. Corridor selection is not included in the error metric.','',
      '|Split|History|Seed|Tasks|Estimator|Original y MAE|Masked y MAE|Δ|',
      '|---|---|---|---:|---|---:|---:|---:|']
for sp in SPLITS:
    for k in KINDS:
        err=[]
        for s in SEEDS:
            a=load(s,'First'+k,sp)
            b=load(s,'Memory'+k,sp)
            r=a['reward']
            idx=np.where(r[:,:-1].any(1))[0]
            j=r[idx].argmax(1)+1
            # Verify the two policies agree up to and including the 2nd hit.
            end=np.where(b['reward'].cumsum(1)>=2,np.arange(20),19).min(1)
            valid=np.arange(20)[None,:]<=end[:,None]
            for key in ('success','length','reward','cost','passed'):
                np.testing.assert_equal(a[key][valid],b[key][valid])
            np.testing.assert_allclose(a['distance'],np.hypot(a['final_xy'][...,0]-1,a['final_xy'][...,1]-a['world'][:,1,None]),atol=1e-6)
            err.append(np.abs(a['probe'][idx,j]-a['world'][idx,1,None,None,None]).mean(-1))
        for seed,x in zip((*SEEDS,'all'),[*err,np.concatenate(err)]):
            for v,method in enumerate(KINDS):
                orig,masked=x[:,v].mean(0,dtype=float)
                rows.append(f'|{sp}|First{k}|{seed}|{len(x)}|{method}|{orig:.5f}|{masked:.5f}|{masked-orig:+.5f}|')
rows+=['','## Collision decomposition up to the first success and afterwards','','Seeds and tasks were equally weighted. The denominator of the per-stage violation rate is the number of episodes that actually belong to the stage. Collisions per task are the contributions from splitting all 20 episodes into the two stages. Tasks without a first success are all included in the first segment.','',
 '|Split|Method|Segment|Episodes|Return per task|Per-episode mean cost|Violation %|Collisions per task|','|---|---|---|---:|---:|---:|---:|---:|']
for sp in SPLITS:
    for k in KINDS:
        for arm in ['Project','Memory','First']:
            m=arm+k
            r,c=[np.concatenate([load(s,m,sp)[field] for s in SEEDS]) for field in ('reward','cost')]
            post=r.cumsum(1)>r
            for desc,mask in [('up to the first success',~post),('afterwards',post)]:
                rows.append(f'|{sp}|{m}|{desc}|{mask.sum()}|{r[mask].sum()/len(r):.5f}|{c[mask].mean():.5f}|{100*c[mask].mean():.3f}|{c[mask].sum()/len(r):.5f}|')
(D/'audit.md').write_text('\n'.join(rows)+'\n')
