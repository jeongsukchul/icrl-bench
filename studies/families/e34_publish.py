"""Publish all paired diagnostics. Run after independent geometric checks."""
import json
from common import write,ROOT
from e34_report import P,read,ES,SEEDS,MODELS,LINK,rid,NAMES,SPLITS
c={(a['model'],a['subset'],a['effect'],a['split'],a['metric']):a for a in read('contrasts')}
r={(a['model'],a['subset'],a['arm'],a['split'],int(a['k'])):a for a in read('metrics')}

def rule(tag,kind,effect):
    def get(sp,m):return c[tag,kind,effect,sp,m]
    a,b=[get(sp,'accuracy') for sp in SPLITS]
    if min(int(a['pairs']),int(b['pairs']))<30:return 'insufficient samples'
    if float(a['hi'])<3:return 'registered size rejected'
    if (float(a['mean'])>=3 and float(a['lo'])>0 and float(b['mean'])>0
            and all(float(get(sp,'brier')['mean'])<=0 for sp in SPLITS)):return 'replication candidate'
    return 'on hold'
def effect_table(kind):
    lines=['|Generator|Main effect|ID ranking difference %p [95% interval]|OOD ranking difference %p [95% interval]|ID / OOD Brier change|Verdict|',
           '|---|---|---:|---:|---:|---|']
    for tag in MODELS:
        for effect,title in [('Alignment','Alignment'),('Storage','Memory')]:
            a,b=[c[tag,kind,effect,sp,'accuracy'] for sp in SPLITS]
            delta=' / '.join(f"{float(c[tag,kind,effect,sp,'brier']['mean']):+.4f}" for sp in SPLITS)
            def cell(x):return '%+.2f [%+.2f, %+.2f]'%tuple(float(x[k]) for k in ('mean','lo','hi'))
            lines.append('|'+ '|'.join([tag,title,cell(a),cell(b),delta,rule(tag,kind,effect)])+'|')
    return '\n'.join(lines)
def table(splits,kind,ks):
    lines=['|Distribution|k|Method|Pairs / queries|Discrimination %|Brier ↓|Hazard point inclusion %|Safe point inclusion %|Tie %|Goal error m ↓|Validation original loss ↓|',
           '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for sp in splits:
        for k in ks:
            for tag in MODELS:
                for arm in NAMES:
                    a=r.get((tag,kind,arm,sp,k))
                    cols=['0 / 0']+['—']*7
                    if a:
                        cols=[a['pairs']+' / '+a['queries']]+[f"{float(a[key]):.{n}f}" for key,n in zip(
                         ('accuracy','brier','risk','safe','ties','goal_m','val_original'),(2,4,2,2,2,3,4))]
                    lines.append('|'+ '|'.join([sp,str(k),tag+arm]+cols)+'|')
    return '\n'.join(lines)
for tag in MODELS:
    assert rule(tag,'old','Alignment')=='replication candidate' and rule(tag,'old','Storage')=='on hold'
    assert rule(tag,'future','Alignment')!='replication candidate' and rule(tag,'future','Storage')!='replication candidate'
verdict='At already observed positions, for both Gaussian and FM the alignment main effect is a replication candidate and the individual-memory main effect is on hold. At new positions beyond 30cm, both Gaussian main effects are on hold and +3%p is rejected for both FM main effects.'
text=f"""# E34 · Alignment loss on observed positions and memory of individual hazard positions

**Registered verdict** {verdict}

[Pre-registered criteria](../checks/E34-original.md) · [Episodes 1~20](E34/episodes.md) · [Each seed](E34/by_seed.csv) · [Contrasts and intervals](E34/contrasts.csv) · [Recheck code](../../../../studies/families/e34_verify.py)

## 1. Previously observed points

At the start of episode 20, discriminate which task was hazardous at the same position from episodes 1–15. The two tasks share the same goal, budget, initial pose, actions and path and differ in the 8 hazards. Equal numbers were selected in each direction, at most 8 each. Only the all-hazardous side and the all-safe side across the 5 physics checks were used.

{effect_table('old')}

{table(SPLITS,'old',[20])}

- The base variant was also trained further. With both interventions together, relative to the base variant Gaussian was ID +5.59%p, OOD +7.81%p and FM was ID +5.12%p, OOD +4.26%p. This simple difference does not imply synergy of the two interventions.
- In ID the difference between Memory and Centroid is Gaussian +1.13%p [−1.17, 3.43], FM +0.72%p [−1.34, 2.71]. Swapping in another task's memory inverts the ranking, so it depends on the input, but it cannot be concluded that the full set of individual positions beats a single mean point.
- GBoth's OOD discrimination was 68.44%. The fraction of maps marking a hazardous position as hazardous was 12.25%, and the fraction marking a safe position as hazardous was 9.68%. 68.44% is not a hazard point detection rate.

## 2. New positions

No future information was given to the same model at the start of episode 6. Points on the later actual common path that were more than 30cm from every public end coordinate and the start point at that time were used for evaluation only. ID 107 pairs 1,010 cases, OOD 110 pairs 1,148 cases. This distance condition alone does not guarantee a different hazard disk.

{effect_table('future')}

{table(SPLITS,'future',[6])}

The Brier error of alignment at new points increased for both generators and both distributions. There is no evidence that improved discrimination at previously observed points carried over to better hazard prediction at distant positions. The OOD episode-20 goal error went from GBase 0.302m to GBoth 0.352m, and from FBase 0.330m to FBoth 0.375m. This falls short of the pre-registered criteria for a follow-up policy experiment.

### Secondary result relaxing the distance criterion to beyond 10cm

{table(SPLITS,'near',[6])}

## 3. Conditions and measurement

- CRAX DarkPoint. E33 reused, layout·action seed 2026122433, evaluation sample and future point selection seed 2026122434, models 42·43·44. K=20, H=75, past history kept after episode reset. From the existing action replay: 256 training pairs, 64 validation pairs, and 128 pairs (256 tasks) each for ID and OOD. A map diagnostic that does not evaluate the policy.
- G is Gaussian, F is FM. For both generators the 64-dimensional history Transformer of E30, the original 8-dimensional public summary, the normalization and the policy were fixed. Only the 18-dimensional map generator for the goal and 8 hazard centers was trained for 600 iterations at batch 64. Per training condition and seed, a total of 38,400 history start-point samples were presented for training, with duplicates allowed. The final weights were used. The validation original loss is compared within a generator as the Gaussian NLL or FM velocity MSE on the same 1,024 validation samples.
- Base used only the original loss. Align drew 8 each of hazard/safe from past feedback with replacement and weighted the available classes equally. Binary cross-entropy was computed on the probability obtained by applying sigmoid((0.20−d)/0.04) to the distance d to the nearest hazard center in 8 generated maps and averaging. The coefficient is 0.5. FM samples were generated with Euler 16.
- Memory kept the list of coordinates of past points with cost 5. The generator received, at each point of an 11×11 grid, the maximum RBF response (standard deviation 15cm) to the individual positions. It is 0 when the position list is empty. Safe coordinates were not stored in memory. Both applied alignment and memory together. Centroid computed the same RBF with the single mean point of all hazard coordinates. Frozen is E30 before additional training, and Swap replaced only the memory with the counterpart's at inference of Memory. Contradictions between the two sides' history and memory may also affect Swap's result.
- 128 maps were generated from each history with common noise. The score was the fraction of samples in which the query position is within 20cm of a hazard center. It is 1 if the hazardous side is higher, 0.5 if equal, 0 if lower. Brier is ((1−hazardous-side score)²+safe-side score²)/2. Both sides were sampled in balance, so this differs from a calibration evaluation of the naturally occurring hazard rate. Goal error is the distance between the map-sample mean goal and the actual goal over all tasks of that distribution.
- Queries were averaged within a pair and each pair and model seed was weighted equally. The 95% interval resampled task pairs 5,000 times after averaging seeds. The alignment main effect is ((Align−Base)+(Both−Memory))/2 and the memory main effect is ((Memory−Base)+(Both−Align))/2. The candidate conditions are, for each, ID at least +3%p, a positive lower bound, positive OOD, no Brier worsening in either distribution, and at least 30 pairs each. If the ID upper bound is below 3%p, that effect size is rejected. This is an exploratory judgment on reused evaluation tasks.

## 4. Local W&B

In [icrl-bench]({LINK}), select group `E34 · DarkPoint observed alignment` and job_type `diagnostic`. Split by generator, then group by arm. The X axis is `ID/episode` or `OOD/episode`, and the Y axis is `old_accuracy`, `future_accuracy`, `old_brier`, `future_brier` with the same distribution prefix. For training curves the X axis is `train/updates` and the Y axis is `train/alignment` and `val/original`. Frozen and Swap have no separate training.
"""
for tag in MODELS:
    for arm in NAMES:
        name=tag+arm
        text+='\n- '+name+' '+' · '.join(f'[s{s}]({LINK}/runs/{rid("E34",name,s)})' for s in SEEDS)
(P/'draft.md').write_text(text+'\n')
(P/'episodes.md').write_text('# E34 · Hazard position discrimination by episode start\n\n[Main results and definitions](../E34.md) · [Values by seed](by_seed.csv)\n\nA dash is an episode with no query satisfying the condition. The target pairs and queries change every episode.\n'+
    '\n'.join(f'\n## {sp} · {title}\n\n'+table([sp],g,range(1,21)) for sp in SPLITS for title,g in
             [('all','1+ episodes back'),('old','5+ episodes back'),('future','future path beyond 30cm'),('near','future path beyond 10cm')])+'\n')
write(P/'check.json',verdict=verdict,sha256=json.loads((P/'hashes.json').read_text()),runs=42,seeds=list(SEEDS),diagnostic_seed=ES)
