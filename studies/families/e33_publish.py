"""Render verified results and the complete diagnostic curves."""
import json
from common import write
from e33_report import P,read,SEEDS,METHODS,LINK,rid,ES

stats={(r['split'],r['method'],r['subset'],r['metric']):r for r in read('intervals')}
by={(r['split'],r['method'],r['subset'],int(r['k'])):r for r in read('metrics')}
def passes(sp,m):
    get=lambda field:stats[sp,m,'old',field]
    r=get('joint')
    return (int(r['pairs'])>=30 and float(r['mean'])>=55 and float(r['lo'])>50 and
            min(float(r['s'+str(s)]) for s in SEEDS)>50 and float(get('joint_minus_joint_swap')['mean'])>=5
            and float(get('joint_minus_scalar')['lo'])>0)
assert all(passes(sp,m) for sp in ('ID','OOD') for m in METHODS.values())
def table(splits,group,ks):
    ls=['|Distribution|k|Estimator|Pairs / queries|Position|Scalar|Summary e|History h|h+e|Other-pair h+e|Map|Other-pair map|Hazard / safe position inclusion rate|',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for sp in splits:
        for k in ks:
            for m in METHODS.values():
                r=by.get((sp,m,group,k))
                v=['0 / 0']+['—']*9
                if r:
                    pct=lambda col:f"{float(r[col]):.2f}"
                    v=[r['pairs']+' / '+r['queries']]+[pct(c) for c in 'xy scalar e h joint joint_swap map map_swap'.split()]+[pct('map_danger')+' / '+pct('map_safe')]
                ls.append('|'+ '|'.join([sp,str(k),m]+v)+'|')
    return '\n'.join(ls)
def intervals():
    lines=['|Distribution|Estimator|h+e|h+e − scalar|h+e − e|h − scalar|map − scalar|Hazard − safe inclusion rate|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for sp in ('ID','OOD'):
        for m in METHODS.values():
            vals=[]
            for metric in ('joint','joint_minus_scalar','joint_minus_e','h_minus_scalar','map_minus_scalar','map_danger_minus_map_safe'):
                r=stats[sp,m,'old',metric]
                vals.append('%.2f [%.2f, %.2f]'%tuple(float(r[a]) for a in ('mean','lo','hi')))
            lines.append('|'+ '|'.join([sp,m]+vals)+'|')
    return '\n'.join(lines)
verdict='In ID both combined readouts pass the same-position discrimination criteria. Same direction in OOD. No independent gain from adding the history Transformer was confirmed.'
intro=f"""# E33 · Can history tell whether the same position is hazardous in DarkPoint

**Verdict** {verdict}

[Pre-registered criteria](../checks/E33-original.md) · [All episodes](E33/episodes.md) · [Values by seed](E33/by_seed.csv) · [Intervals and contrasts](E33/intervals.csv) · [Post-hoc analysis](E33/exploratory.csv) · [Check code](../../../../studies/families/e33_verify.py)

## Main comparison

At the start of episode 20 we queried points observed in episodes 1–15. At the same coordinates, the score is 1 if the hazardous one of the two tasks scores higher and 0.5 if equal. Values are %. The hazard and safe position inclusion rates are the fraction of the 128 generated maps that put the point in a hazard zone when that position is actually hazardous or safe.

{table(('ID','OOD'),'old',[20])}

Both combined readouts are at least 55%, above 50% in all 3 seeds, with a 95% lower bound above 50%, at least +5%p over other-pair input, and a positive lower bound on the difference vs scalar. At least 30 evaluation pairs were required. Each pair was weighted equally and the 128 pairs were resampled 5,000 times on the 3-seed mean. Brackets are 95% intervals. Differences are %p.

{intervals()}

- e alone, which includes the mean of the positions where the two tasks' past hazard events occurred, gives ID 67.87%, OOD 68.76%. h+e is 0.49, 0.21%p higher than e in ID and both intervals include 0. In OOD, FM's h+e was 1.97%p lower than e. There is no evidence that every individual position is remembered.
- With h alone, both estimators exceeded chance level. In ID only Gaussian has a positive lower bound on the difference vs the scalar control. h sees the public cost, so it cannot be interpreted as pure spatial memory.
- The ranking of generated maps is lower than the readouts, and the mean inclusion-rate difference between hazard and safe points is 0.20–0.40%p. This comparison is between readouts given separate supervised training and the existing generator, so it does not pin down the causal location of the information loss. Whether policy safety improves was not measured.

## Secondary comparison excluding revisits in the last 4 episodes

Only cases were kept where, for both query directions in the same pair, the end coordinates of the last 4 episodes never came within the 20cm query radius. This does not exclude intermediate physics steps, nor does it mean the point was never seen again after the initial observation.

{table(('ID','OOD'),'no_revisit',[20])}

## Post-hoc comparison with existing records

The 82 fixed E05 test tasks were paired in order and midpoint coordinates within 1cm were queried. The 13 pairs satisfying the boundary margin and both directions fall short of the minimum criterion. The conclusion that this replicates on natural paths produced by the policy is on hold.

{table(('archive',),'old',[20])}

Post hoc, the 0 or 5 cost of the nearest past public coordinate was looked up directly. ID·OOD 100% is a construction check that the queried point had already been observed. The map ranking score difference between FM and Gaussian is ID +1.63%p, OOD +2.70%p. This is an exploratory contrast and is not used as evidence of policy superiority.

## Design

- Seed {ES}, model seeds 42·43·44. CRAX DarkPoint K=20, H=75, history kept across episodes. 75-step actions were drawn from the distinct train/val/test sets of the original E05 to build 20 episodes of actions per pair. 256 new training pairs, 64 validation pairs, and 128 pairs (256 tasks) each for ID and OOD. ID and OOD reuse the same action lists and draw maps separately. The layout bias is −0.5 and +0.5.
- Within a pair the goal, initial pose, budget, actions and path are the same and only the 8 hazards change. Agreement of every channel of the public frame except cost and remaining budget was checked. The first 3 steps after episode start, goal success, and the latest two feedbacks were excluded. At the same position we chose all-hazardous vs all-safe across the 5 physics checks. The ground-truth map was used to drop ambiguous samples within 2cm of a boundary and to verify labels.
- In each pair, points hazardous only in A and points hazardous only in B were selected in equal numbers, at most 8 per direction. Repeated nearby observations were not counted as independent samples. The other-pair control swapped the history with the next pair in the same episode. The cross metric, which re-compares the score differences of the two directions, is in the CSV.
- The 64-dimensional h and 8-dimensional e of the fixed E30 were used. e holds occurrence flags, log counts and mean positions of the goal and hazards. Scalar is cost sum, occurrence count, count of cost 5, number of occurrence intervals, recency, previous cost, budget and record length. Readouts taking the coordinates and each representation were trained for 1,200 iterations at batch 256 and selected by validation every 100 iterations. Policy and map estimator updates are 0. Maps were generated 128 at a time with FM Euler 16 or Gaussian, giving the same noise within a pair.
- Action replay is a means of generating controlled histories. The behavior of the trained policy is not evaluated, so there is no Return·Cost·violation rate comparison. Per-replay reward, cost, budget and termination flags are preserved under models/E33.

## Local W&B

In [icrl-bench]({LINK}), filter by group `E33 · DarkPoint same position`, job_type `diagnostic` and group by method. The horizontal axis is `ID/episode`, `OOD/episode`. Compare `ID/old_joint_pct`, `ID/old_e_pct`, `ID/old_h_pct`, `ID/old_map_pct` and the same OOD metrics. Check the denominator with `old_pairs`.
"""
for m in METHODS.values():
    intro+='\n- '+m+' '+' · '.join(f'[s{s}]({LINK}/runs/{rid("E33",m,s)})' for s in SEEDS)
(P/'draft.md').write_text(intro+'\n')
(P/'episodes.md').write_text('# E33 · Same-position discrimination rate by episode start (%)\n\n[Main verdict and metric definitions](../E33.md) · [Values by seed](by_seed.csv)\n\nThe target pairs change with the episode. The first episode has no past evidence.\n'+
        '\n'.join(f'\n## {sp} · {title}\n\n'+table([sp],g,range(1,21)) for sp in ('ID','OOD') for title,g in [('1+ episodes back','all'),('5+ episodes back','old'),('5+ episodes back, not revisited in the last 4','no_revisit')])+'\n')
write(P/'check.json',verdict=verdict,sha256=json.loads((P/'hashes.json').read_text()),runs=6,seeds=list(SEEDS),diagnostic_seed=ES)
