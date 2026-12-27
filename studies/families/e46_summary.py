from e46_report import *
dest=outdir('E46')

def score(a,m,sp,metric='score'):
    return np.asarray([job(a,m,s)[1][-1][sp+'/'+metric] for s in SEEDS])
def paired_ci(sp):
    # Reuse the same resampled map for all seeds and both conditions.
    delta=[]
    for s in SEEDS:
        ix=np.arange(320)//32%2==SP.index(sp)
        x,y=[np.load(raw(a,'FM',s))['score'][ix].mean(1) for a in ['BC','Multi']]
        delta.append(y-x)
    g=np.random.default_rng(2026122446)
    return np.quantile(np.mean(delta,0)[g.integers(160,size=(2000,160))].mean(1),[.025,.975])
def main():
    with (dest/'geometry.csv').open() as f:g=list(csv.DictReader(f))
    assert len(g)==36
    assert (dest/'by_seed.csv').is_file()
    with (dest/'by_seed.csv').open() as f: assert len(list(csv.DictReader(f)))==54
    b,u=[np.stack([score(a,'FM',sp) for sp in SP]) for a in ('BC','Multi')]
    improvement=1-u.mean(1)/b.mean(1)
    wins=(u<b).sum(1)
    harm={k:[(score('Multi','FM',sp,k)-score('BC','FM',sp,k)).mean() for sp in SP] for k in ['actor_mse','cost_mse']}
    fail=max(harm['actor_mse'])>.002 or max(harm['cost_mse'])>.02
    passed=improvement[0]>=.10 and improvement[1]>=0 and wins[0]>=2 and not fail
    verdict='candidate for follow-up validation' if passed else 'this alignment configuration rejected' if fail or max(improvement)<=0 else 'inconclusive'
    lines=['# E46 · Distribution recovery of the Teacher and Student aligned by action distance','',
          f'**{verdict}**. The error reduction of Multi FM relative to BC FM is ID {improvement[0]:+.2%}, OOD {improvement[1]:+.2%}. The error decreased in {wins[0]}/3 and {wins[1]}/3 seeds respectively. The preconditions were ID at least 10% and no OOD degradation, at least 2 seeds on ID, and preservation of the true-code action and cost estimate.',
          f"Change in true-code action MSE ID {harm['actor_mse'][0]:+.6f}, OOD {harm['actor_mse'][1]:+.6f} (upper limit +0.002). Change in standardized Vcost MSE ID {harm['cost_mse'][0]:+.6f}, OOD {harm['cost_mse'][1]:+.6f} (upper limit +0.02).",
          '', '## Primary comparison · FM sample action error','',
          '|Seed|BC ID|Multi ID|BC OOD|Multi OOD|','|---|---:|---:|---:|---:|']
    for i,s in enumerate(SEEDS):lines.append(f'|{s}|{b[0,i]:.6f}|{u[0,i]:.6f}|{b[1,i]:.6f}|{u[1,i]:.6f}|')
    for sp in SP:
        lo,hi=paired_ci(sp)
        lines.append(f'\n{sp} auxiliary interval of the Multi−BC mean difference [{lo:+.6f}, {hi:+.6f}]. 2,000 map-level bootstrap draws, with the 3 training seeds fixed.')
    lines+=['','## Offline diagnostic','',
            'The smaller the error, the closer to the uniform distribution over the two correct actions. The 128 actions of FM Euler 16 were kept individually. It is the per-coordinate squared error with 64 assigned to each answer so that cost is minimal. Point must hit both answers with one action, so it is disadvantaged by the objective. The alignment effect is compared within each estimator.','',
            'Original fixes the existing Teacher and trains only the estimator anew. BC is unaligned re-distillation. Single aligns z along one direction fixed per map, and Multi uses the mean squared action distance over 16 directions. Cost mixes Multi and the frozen cost V distance half and half. Local applies a distance loss to u, the first hidden layer of the actor with the current observation as input. Its gradient also flows into the encoder.',
            '','The last two ρ are post-hoc checks. They are the Spearman between the 16-direction action distance of the existing Teacher and the new z distance, and between the first-observation action distance and the u distance. The true-code columns are the respective MSE against the actual command and cost prediction of the original Teacher. Cost values were standardized on the training maps.']
    for sp in SP:
        lines+=['',f'### {sp}','','|Representation|Point|Gaussian|FM|True-code action|True-code cost V|z ρ|u ρ|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for a in ARM:
            vals=[score(a,m,sp).mean() for m in EST]+[score(a,'FM',sp,k).mean() for k in ['actor_mse','cost_mse']]
            corrs=[np.mean([float(row[k]) for row in g if row['split']==sp and row['arm']==a]) for k in ['z_vs_16','u_vs_one']]
            lines.append(f'|{a}|'+''.join(f'{v:.6f}|' for v in vals)+''.join(f'{v:.3f}|' for v in corrs))
    lines+=['','## Scope and reproduction','',
      'Training seeds 42–44, 1,024 stored maps and 256 validation maps per seed. Evaluation 2026121791–95, the same 160 ID and 160 OOD maps as E45, 6 pairs of the two remaining directions per map. Checked only at the actual first pose. The 16 heading angles are not a time order or independent tasks. The goal and all 8 hazards are used, and the estimator receives the public goal absolute values, hazard coordinates and remaining-direction mask. The problem of inferring the mask from the actual history was excluded.',
      '15 new Teachers × 1,200 updates, each batch 64 maps × 4 directions. 54 estimators × 1,600 updates × 256 samples. Compared on the same training maps and random numbers, and the last model was saved. Online transitions 0. Actual Return, Cost and violation rate were not measured. Predicted V differs from observed cost.',
      'In the check, all assignment costs were re-sorted by projecting onto the direction joining the two answers. Some were also checked against linear assignment. In the first run, 3 seeds stopped before updating because of a tolerance problem in the float32 comparison with the stored budget. A maximum difference of 5.97e−8 or less was confirmed and the tolerance adjusted. The floating-point deviation of Point on identical input was below 1e−6. No model was retrained in this check.',
      '', '[Per-seed error](E46/by_seed.csv) · [Representation distance](E46/geometry.csv) · [Models](../models/E46/) · [Raw data](../raw/) · [Preceding evidence](E45.md)',
      '', 'In W&B pick config.estimator=FM and config.representation=BC or Multi. Compare train/loss and validation/loss against updates, and ID/score and OOD/score. The same Teacher curve is shared across estimators.']
    report('E46',lines,verdict,[raw(*k) for k in KEYS],jobs46)
if __name__=='__main__':main()
