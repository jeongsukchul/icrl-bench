import numpy as np
from e45 import D,stats,rho
from shape_publish import package,report
from functools import lru_cache
S=range(42,45)
@lru_cache(None)
def load(s):return dict(np.load(D/f'E45-{s}.npz'))
def jobs45():
    for s in S:
        f=load(s)
        for m in ('fm','gaussian'):
            row={}
            for i,sp in enumerate(['ID','OOD']):
                for k,v in stats(f,i,m).items():row[sp+'/'+k]=float(v)
            row['Alchemy/rho1']=rho(f['al_z'],f['al_d'][:,0])
            row['Alchemy/rho3']=rho(f['al_z'],f['al_d'].mean(1))
            z=f['al_pair_z'][f['al_same']]
            tv=f['al_'+m][f['al_same']]
            assert len(z)>=10
            row['Alchemy/pairs']=len(z)
            row['Alchemy/TV']=float(tv.mean())
            row['Alchemy/correlation']=rho(z,tv)
            yield package('E45','Behavior geometry','Gaussian',m.upper() if m=='fm' else 'Gaussian',s,[row],
                          eval_seed=2026122445,protocol='20261219_behavior_geometry',frozen=True)
def ci(group,m):
    counts=np.random.default_rng(2026122445).multinomial(160,np.ones(160)/160,2000)
    ds=[]
    for s in S:
        f=load(s)
        w=f['strata'][f['split']==group]
        y=f[m][f['split']==group]
        def avg(i):
            a=(w<10)&(w%2==i)
            return (counts@(a*y).sum(1))/(counts@a.sum(1))
        ds.append(avg(1)-avg(0))
    return np.quantile(np.mean(ds,0),[.025,.975])
def build():
    jobs=list(jobs45())
    lines=['# E45 · Teacher representation distance and action error','',
      'A diagnostic reusing development maps. On 42–44, evaluation 2026121791–95, 6 pairs each were checked on 160 maps each for ID and OOD. The two candidates share the goal absolute values, 8 hazards and public mask and differ only in goal direction. 26 first observations, 32 codes, the same 128 samples as E44. The 16 observations that change only the initial heading angle do not represent future trajectories. Environment transitions and training 0.',
      '','## Controlled DarkPoint','',
      'ρ₀ and ρ₁₆ are the Spearman between latent distance and the action distance at the actual first heading and over the common 16 headings. Standardized is ρ₁₆ after per-column correction of z. Within the half with small current action distance, the lower and upper halves of z distance were split per decile. Near and far are the action errors of 240 pairs each. The per-coordinate squared error with 64 samples assigned at minimum cost to each of the two correct commands was used. Nearest diff is when the assignment-count limit is lifted. Partial ρ is the rank correlation of z distance and error after linearly removing the ranks of goal distance and the two action distances over all pairs.','',
      '|Condition|Estimator|Seed|ρ₀|ρ₁₆|Standardized|Near|Far|Diff|Nearest diff|Partial ρ|',
      '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for i,sp in enumerate(['ID','OOD']):
        for m in ['FM','Gaussian']:
            rows=np.array([[r[0][sp+'/'+k] for k in ('rho0','rho16','normalized','near','far','delta','nearest_delta','partial')] for meta,r in jobs if meta['config']['method']==m])
            for s,v in zip([*S,'mean'],[*rows,rows.mean(0)]):
                lines.append(f'|{sp}|{m}|{s}|'+''.join(f'{x:.5f}|' for x in v))
            if not i and m=='FM':gate=int(((rows[:,1]<.85)&(rows[:,5]>0)).sum())
    verdict=f'{gate}/3 seeds · '+('offline alignment comparison criterion passed' if gate>=2 else 'expansion on hold')
    lines[1:1]=['',f'**{verdict}**. On ID, ρ₁₆ must be below 0.85 and the FM error must be larger on the far side. The criterion is 2 or more seeds. Co-variation of action error and distance does not guarantee a causal effect of compression.']
    lines+=['','95% intervals of the mean difference from 2,000 map-level resamples, with the original strata fixed and training seeds fixed.']
    for i,sp in enumerate(['ID','OOD']):
        for m in ['fm','gaussian']:
            lo,hi=ci(i,m)
            lines.append(f'- {sp} {m} [{lo:.5f}, {hi:.5f}]')
    lines+=['','## Alchemy','',
            '1 Teacher, 48 sign permutations, 1,128 rule pairs. All 168 pairs with the same first-axis optimal potion differ in action on at least one other axis. Student error was computed only for the E44 2-candidate cases with the same first-axis optimal action. The FM set policy of E44 was fixed, and on the first axis the mean action probabilities of 8 bundles of 16 samples per estimator were compared with the Teacher mixture. The trained control policy has an objective different from mixture imitation, so TV does not indicate performance.',
            '','|Estimator|Seed|1-axis ρ|3-axis ρ|Pairs checked|TV|ρ of distance and TV|','|---|---|---:|---:|---:|---:|---:|']
    for meta,r in jobs:
        c=meta['config']
        lines.append(f"|{c['method']}|{c['seed']}|"+''.join(f"{r[0]['Alchemy/'+k]:.4f}|" for k in ['rho1','rho3','pairs','TV','correlation']))
    lines+=['','[Design review](../checks/E45-design.md) · [Errors and per-candidate raw data](../raw/) · [Preceding diagnostic](E44.md)','In W&B compare ID/delta, OOD/delta, ID/rho16, OOD/partial, Alchemy/TV.']
    report('E45',lines,verdict,[D/f'E45-{s}.npz' for s in S],jobs45)
if __name__=='__main__':build()
