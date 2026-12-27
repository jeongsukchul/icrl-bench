"""Render the paired comparisons, splits and seed checks for the retrospective report."""
import pandas as pd
from audit_cross_task import D, f
s=pd.read_csv(D/'scores.csv')
b=pd.read_csv(D/'deltas.csv')
r=pd.read_csv(D/'ranks.csv')
p=pd.read_csv(D/'probes.csv')
sens=pd.read_csv(D/'sensitivity.csv')
fmt=lambda x:'—' if pd.isna(x) else f'{x:,.3f}'
gap=lambda x:'—' if pd.isna(x) else f'{x:+,.3f}'
def triplet(row):
    if pd.isna(row.C):return f'{fmt(row.R)} / {row.S:.2f}%'
    return f'{fmt(row.R)} / {row.C:.3f} / {row.V:.2f}% / {row.S:.2f}%'
def ci(a,b):
    if pd.isna(a):return '—'
    return f'[{gap(a)}, {gap(b)}]'
l=['# Evidence and seed sensitivity by task','',
   '[Summary and interpretation](README.md) · [Full episode comparison tool](viewer.html) · [Local W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
   'Safety tasks: cumulative Return / mean Cost / episode violation rate / mean success rate; others: cumulative Return / mean success rate. History kept across episodes. Variants differing in history length, number of samples, controller or ground-truth input are interpreted separately. Truth and Expert are privileged diagnostics, SawyerFM is a hand-written controller. Seed order 42·43·44. Per-contrast differences are the first method minus the second.',
   '','The world interval is paired resampling with the three models fixed. The crossed interval samples seeds and worlds each with replacement and keeps all episodes of each combination. 2.5~97.5 percentiles of 4,000 resamples; Alchemy uses units of 48 rules. The seed t interval is a separate sensitivity analysis using the sample standard deviation of the 3 per-seed differences. All three intervals are before multiple-comparison correction and do not replace the original verdicts. The LOO range is the range of the three means with one seed left out.','']
pairs=[('ASTEROIDFull','DPTFull'),('FM1Full','Gaussian1Full'),('FM1Full','PointFull'),('FM8Full','Gaussian8Full'),('FMStudent','FM1Full'),('FM1FullZ','FM1Full'),('FM1FullHold','FM1Full'),('BCFM','FMStudent'),('AdaptFM','BCFM'),('VisitFM','AdaptFM'),('EstFM','AdaptFM'),('EstFM','VisitFM'),('AdaptFM','AdaptGaussian'),('VisitFM','VisitGaussian'),('EstFM','EstGaussian'),('EstFM','EstPoint'),('TruthStudent','FMStudent'),('TruthAdapt','AdaptFM')]
for i,e in f.ENV.items():
    name,n,k,h,*_=f.TASKS[e]
    parent=f.PARENTS[i]
    done=(D.parent/f'E{i}.md').exists() and len(s[(s.id==i)&(s.method=='EstFM')])
    exps=[e,parent]+([i] if done else [])
    link=' · '.join(f'[E{x}](../E{x}.md) [episodes](../E{x}/episodes.md)' for x in exps)
    l+=['',f'## {name}  ·  E{i}', '',f'Evaluation {f.eval_seed(e)} · {n} per split · K={k} · H={2 if i==111 else h} · '+link,'']
    if not done:l+=['Before verification of the new evaluation. Only the existing raw data are shown.','']
    else:l+=[next(x for x in (D.parent/f'E{i}.md').read_text().splitlines() if 'Original verdict ' in x),'']
    l+=['|Method|ID|OOD|OOD Return 42 / 43 / 44|OOD discovery %|Success after discovery %|Reward per success / failure episode|','|---|---:|---:|---:|---:|---:|---:|']
    q=s[s.id==i]
    t=q.set_index(['split','method','seed'])
    for m in q.method.unique():
        a=t.loc['ID',m,'mean'];o=t.loc['OOD',m,'mean']
        z=' / '.join(fmt(t.loc['OOD',m,str(seed)].R) for seed in f.SEEDS)
        l+=[f'|{m}|{triplet(a)}|{triplet(o)}|{z}|{fmt(o.D)}|{fmt(o.post)}|{fmt(o.hitR)} / {fmt(o.missR)}|']
    l+=['','### OOD differences and uncertainty','',
        '|A − B|ΔR 42 / 43 / 44|Mean ΔR|ΔCost / Δviolation %p|Δsuccess %p|World interval|Crossed interval|Seed t interval|LOO range|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x,y in pairs:
        u=b[(b.id==i)&(b.split=='OOD')&(b.A==x)&(b.B==y)]
        if u.empty:continue
        z=u.iloc[0]
        l+=[f'|{x} − {y}|{gap(z.s42)} / {gap(z.s43)} / {gap(z.s44)}|{gap(z.delta)}|{gap(z.dCost)} / {gap(z.dViolation)}|{gap(z.dSuccess)}|{ci(z.worldLo,z.worldHi)}|{ci(z.crossLo,z.crossHi)}|{ci(z.seedLo,z.seedHi)}|{ci(z.looMin,z.looMax)}|']
    l+=['','The training-history diagnostic used 8 histories at episode starts × 64 samples. The mode fraction of a single-axis KDE cannot be read as multimodality of the full distribution. The energy ratio is the seed median of the squared action difference induced by two independent samples on the initial self-visit training history, compared with the existing Adapt.','',
    '|Estimator|Sample MSE|Latent multimodal %|Action multimodal %|Action variance|Visit / Adapt energy|Est / Adapt energy|','|---|---:|---:|---:|---:|---:|---:|']
    for g in ('Gaussian','FM'):
        a=p[(p.task==name)&(p.method==g+'1Full')].mean(numeric_only=True)
        def ratio(x):return fmt(sens[(sens.id==i)&(sens.method==x+g)].ratio.median())
        l+=[f"|{g}|{fmt(a.sample_mse)}|{100*a.latent_peak_fraction:.2f}|{100*a.action_peak_fraction:.2f}|{a.action_variance:.4g}|{ratio('Visit')}|{ratio('Est')}|"]
(D/'evidence.md').write_text('\n'.join(l)+'\n')
