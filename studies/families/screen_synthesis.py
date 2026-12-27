from screen_spec import *
from results import csvout
import csv,math
D=REPO/'research/evidence/20261220_adaptation'
def read(f):return list(csv.DictReader(f.open()))
def fmt(z):return f'{float(z):.2f}' if z else '—'
def rcv(row):return ' / '.join(fmt(row[k]) for k in ('R','C','V_pct'))
def rr(e,s,m):return table[e,s,m]
table={(a['experiment'],a['split'],a['method']):a for a in read(D/'endpoints.csv')}
curves=read(D/'curves.csv')
L=['# Adaptation evaluation separating discovery from repeated success','',
   '[Per-episode comparison view](adaptation.html) · [E01–E69 originals and new tasks](INDEX.md) · [All-episode CSV](curves.csv) · [Final-score CSV](endpoints.csv) · [Local W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
   '## Conclusion','',
   'In E69, restoring the action difference that plain distillation reduced increased discovery. In the new tasks, restoring the plan difference to about 83% moved the success rate in both directions. Gaussian exceeded the registered baseline on Reacher3 and the corridor task. In both tasks the 95% interval of the difference from Frozen, which executes the plan as is, includes 0. Evidence that FM is superior because it preserves multimodality is insufficient.',
   '',
   'Evaluation ran up to k episodes while keeping the K of the existing training. As k grows, cumulative Return rises even when only the success opportunities increase. Per-episode Return should also be checked in the view. The final score is cumulative Return / mean Cost / violation rate of complete episodes (%). When there is no safety budget it is shown as —. There is no retraining per K and no extrapolation after the end of evaluation.',
   '',
   '## 1. Existing tasks','',
   'Three seeds 42·43·44, history retained across episodes. Phase 3D, E50 and E69 use 256 maps per split, K20 H75, budget restored every episode. Evaluation seeds are 2026121571, 2026122450 and 2026122469 respectively. Phase 3D is online training and does not match the E50·69 Mix perturbation. E50 used frozen policies; E69 trained the Student actor in Offline, Relation and others.',
   '',
   'E51 Push has 50 per split K10 H500, E52 Alchemy 1,536 K10 H2, E53 XLand 256 K20 H243, E54 Darkroom Easy/Hard 20/80 each K40 H100/200. Evaluation 2026122451–54. None has a safety budget. The separate Student retraining of E55–67 is kept apart in [each original](INDEX.md) and the comparison view.',
   '','|Experiment|Method|ID R / C / violation %|OOD R / C / violation %|','|---|---|---|---|']
keep={'3D':['scared__history_only','gaussian__sample8','fm_sample__sample8'],
      'E50':['Mix · '+a+m for a in ('FM','Gaussian') for m in ('Base','Hold','Z')],
      'E69':[m for e,s,m in table if e=='E69' and s=='ID']}
for e in range(51,55):
    keep[f'E{e}']=[m for n,s,m in table if n==f'E{e}' and s=='ID' and m.endswith(('FMBase','GaussianBase','Direct','DirectIP','FMZ','GaussianZ'))]
def show(e,m):
    L.append(f"|{e}|{m}|{rcv(rr(e,'ID',m))}|{rcv(rr(e,'OOD',m))}|")
for e in ['3D','E50','E51','E52','E53','E54','E69']:
    for m in keep[e]:show(e,m)
L+=['','## 2. Multimodality, action difference, outcome','','In the goal-only DarkPoint initial fixed projection of [E44](../../../runs/track_a_1215/families_1218/reports/E44.md), after standardizing each distribution, the share with multiple peaks at KDE bandwidth 0.35 was 98.75% for the empirical prior, 0% for FM and 0% for Gaussian. This is a separate diagnostic run with 512 samples and 5 seeds. These numbers cannot be applied to the actual posterior of E69 or to all coordinates.',
    '', 'The validation action-difference retention rate of E69 is the expected sum of squared Student action differences for two samples at the same observation, divided by the corresponding value of the frozen Teacher, then averaged over 3 seeds. It is validation data separate from the runs of the two splits. Loss is 100% minus the retention rate. [Raw data](../20261220_e69/accounting.csv).',
    '', '|Estimator|Distillation|Validation retention %|Loss %|ID discovery at 5 / 20 episodes %|OOD discovery at 5 / 20 episodes %|OOD success upper bound / later failures|','|---|---|---:|---:|---|---|---|']
a={(t['est'],t['arm'],t['split']):t for t in read(D.parent/'20261220_e69/accounting.csv') if t['seed']=='all' and t['mode']=='Base'}
for est in models:
    for arm in arms:
        i,o=[a[est,arm,sp] for sp in SPLITS]
        x=float(i['energy_ratio'])*100
        hit=lambda t:'/'.join(f'{100*float(t[j]):.2f}' for j in ('D5','D20'))
        L.append(f"|{est}|{arm}|{x:.2f}|{100-x:.2f}|{hit(i)}|{hit(o)}|{fmt(o['ceiling'])} / {fmt(o['miss'])}|")
L+=['','### Re-examination of saved E69 models\n\nIn E69 the multi-peak detection rate over 32 coordinates before and after the ±1 clip is FM 10.75 → 41.99%, Gaussian 9.55 → 38.48%. [Same-sample check](CLIP.md). This difference cannot be used to estimate the number of hypotheses in a high-dimensional task.','',
    'Post hoc diagnostic. On the 82 existing validation maps, the episode-start history and observation were fixed and the same 32 independent random draws were used each. A common random tensor was generated once for several maps of the same episode. The standardized KDE bandwidth for the first z coordinate and the first tanh action coordinate is 0.35. The conditions are valley depth 20% and lower-peak height 25%. It is sensitive to sample count, projection and saturation, and the actual number of modes is unknown. The action difference is the sum of 2×sample variance, equal to the mean squared distance between two samples. Because it looks only at the episode start, it differs from the random-visit-time validation above.',
    '', '|Estimator|Policy|z multi-peak %|Action multi-peak %|Action energy retention %|Loss %|','|---|---|---:|---:|---:|---:|']
probe=[]
for est in models:
    ds=[dict(np.load(D/f'probe-{s}-{est}.npz')) for s in SEEDS]
    for arm in arms:
        z=np.concatenate([x['z0'] for x in ds])
        p=np.concatenate([x[arm] for x in ds])
        t=np.concatenate([x['Frozen'] for x in ds])
        scale=lambda x:2*np.var(x,axis=2,ddof=1).sum(-1)
        stats=dict(zpeaks=peaks(z)*100,apeaks=peaks(p[...,0])*100,energy=scale(p),reference=scale(t))
        for j in range(20):
            probe.append(dict(est=est,arm=arm,k=j+1,**{name:v[:,j].mean() for name,v in stats.items()}))
        ratio=stats['energy'].mean()/stats['reference'].mean()*100
        L.append(f"|{est}|{arm}|{stats['zpeaks'].mean():.2f}|{stats['apeaks'].mean():.2f}|{ratio:.2f}|{100-ratio:.2f}|")
csvout(D/'validation69.csv',probe)
null=100*peaks(np.random.default_rng(2026122469).normal(size=(10000,32)).astype('f')).mean()
L+=['',f'Multi-peak detection under 10,000 standard-normal draws {null:.2f}%. [Per-episode diagnostics](validation69.csv). Multiple peaks can remain after standardization even when the width has almost vanished. Retention rates of different experiments are not summed.',
    '', '## 3. Five additional tasks','',
    'Evaluation 2026122471–75, models 42·43·44, history retained. E71 uses 256 Fresh each K20 H243; only Clear erases the past every episode after the first success. E72–75 use 64 per split, Lake K10 H36, Reacher K3 H300, Hidden-route K20 H75. Only E75 has an episode budget of 0. The outer-ring evaluation of Reacher is inside the ID support, and episodes that achieved the last goal are separated from the actual reward sum. E75 is a separate 2D control task. Since the ground-truth plan always succeeds under the speed and start-point perturbation, it cannot be regarded as a strong OOD test.',
    '', 'E71 fixed the policy of E53. Actions and rewards were identical up to the first success. True is a privileged code. In Swap the public goal differs from the goal of the swapped code, so it is not a control that changes only the rule. In both splits there were 0 overlaps with training rule IDs and the minimum L2 distance of swapped codes was at least 1.29. The True−Swap OOD success-rate difference was FM +3.28%p, Gaussian +3.75%p. Base−Clear was +1.02 and +1.69%p. The +3%p practical baseline for ground-truth injection was rejected, but whether this is due to code compatibility or lack of information is left on hold.',
    '', 'In E72–75 the plan estimator is a history Transformer and the policy is a residual MLP that takes the history and a sample. Previous plans and outcomes of the same public history were used. Frozen executes the estimated plan as is, Offline uses MSE to the ground-truth plan, Relation preserves the differences between estimated plans. The low-level controller was frozen. This differs from E69, which directly preserves the actions of the Teacher network. Direct differs from Point only in initialization. Hold keeps the successful random draw. Since the history changes every episode, the successful plan itself can change.',
    '', 'The weak-baseline problem raised in the independent review was confirmed. On a fixed history, for a plan x drawn independently of the ground truth, jointly minimizing MSE and the two-sample difference-preservation loss gives an optimal coefficient of 2λ/(1+2λ) for the centered output. With λ=5 the energy ratio is (10/11)² ≈ 82.64%. The observed 83% can be explained by the objective itself. This derivation does not carry over directly to E69, which used KL and a nonlinear Teacher.',
    '', '144 Reacher trajectories were additionally compared with the original implementation to confirm 300-step positions, rewards and final success. A limitation is that the same seed was used for training start points and goal generation. Evaluation uses a separate random stream. [Verification](audit.log) · [Additional contrasts](extra_contrasts.csv) · [Per-seed and W&B originals](INDEX.md)',
    '', '|Experiment|Method|ID R / C / violation %|OOD R / C / violation %|','|---|---|---|---|']
for e in TASKS:
    keep[f'E{e}']=methods(e)
    for m in methods(e):show(f'E{e}',m)
L+=['','### OOD episode completion-rate difference and plan diagnostics','',
    'The additional comparisons are task-level paired bootstrap 95% intervals and do not include the uncertainty of the training-seed population. The KDE null baseline is 9.5–9.9%. Diagnostics were measured on a common random-plan history. E71 is the ratio of action probability vectors relative to the Teacher; E72–75 are ratios relative to the estimated plan itself. [All ID/OOD](diagnostics.csv).',
    '', '|Experiment|Estimator|Plan multi-peak %|Retention rate Offline → Relation %|Relation−Offline %p|Relation−Frozen %p [95%]|','|---|---|---:|---|---:|---|']
d={(x['e'],x['method']):x for x in read(D/'diagnostics.csv') if x['split']=='OOD'}
extra={(x['e'],x['method'],x['two']):x for x in read(D/'extra_contrasts.csv') if x['split']=='OOD' and x['one']=='RelationBase'}
for e in ['72','73','74','75']:
    for m in models:
        orig,rel=[d[e,m+j+'Base'] for j in ('Offline','Relation')]
        x=extra[e,m,'FrozenBase']
        L.append(f"|E{e}|{m}|{fmt(orig['zpeaks'])}|{fmt(orig['ratio'])} → {fmt(rel['ratio'])}|{fmt(extra[e,m,'OfflineBase']['delta'])}|{fmt(x['delta'])} [{fmt(x['lo'])}, {fmt(x['hi'])}]|")
L+=['','## 4. As episodes accumulate','','Each cell is cumulative Return / mean Cost / episode violation rate (%) up to k. [All time points and methods](adaptation.html).']
for e,ms in keep.items():
    for sp in SPLITS:
        k=rr(e,sp,ms[0])['K']
        ticks=sorted(set(x for x in [1,2,3,5,10,20,int(k)] if x<=int(k)))
        L+=['',f'### {e} · {sp}','','|Method|'+'|'.join(str(x) for x in ticks)+'|','|---|'+'---:|'*len(ticks)]
        for m in ms:
            vals=[v for v in curves if v['experiment']==e and v['method']==m and v['split']==sp and int(v['k']) in ticks]
            L.append('|'+m+'|'+'|'.join(' / '.join(fmt(v[j]) for j in ['R_sum','C_mean','V_prefix_pct']) for v in vals)+'|')
(D/'README.md').write_text('\n'.join(L)+'\n')
