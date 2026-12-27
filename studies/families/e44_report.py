from e44_view import r,d,rows,avg
from e44_stats import SPEED,CONT,D
from shape_publish import ROOT,report,package
import numpy as np,json,csv
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
tasks=['Corners','Alchemy','RoomZ','RoomRaw','Goal','Full','Raw','darkpoint','Car','XLand','Push','Nav',*SPEED]
def jobs44():
    for s in range(42,48):
        for m in ('Gaussian','FM','Exact','FMplus'):
            records=[]
            for i,t in enumerate(tasks):
                for x in rows:
                    if x['seed']!=s or x['method']!=m or x['task']!=t:continue
                    group=x['group']
                    if group not in ('Multi','TestAll','IDAll','OODAll','IDM2','IDM4','IDM8','TestT0','TestT1','TestT2','ID','OOD'):continue
                    rec=dict(task_index=i,group_index=['Multi','TestAll','IDAll','OODAll','IDM2','IDM4','IDM8','TestT0','TestT1','TestT2','ID','OOD'].index(group))
                    rec.update({k:v for k,v in x.items() if k not in ('task','method','group','seed')})
                    records.append(rec)
            if records:
                assert len(records)<100
                yield package('E44','Latent audit','Gaussian',m,s,records,task_labels=tasks,
                    group_labels=['Multi','TestAll','IDAll','OODAll','IDM2','IDM4','IDM8','TestT0','TestT1','TestT2','ID','OOD'],
                    eval_seed=2026122444,protocol='20261219_latent_audit',frozen=True)

def table(fields,values):
    return ['|'+'|'.join(fields)+'|','|---|'+'---:|'*(len(fields)-1)]+['|'+'|'.join(str(x) for x in row)+'|' for row in values]+['']
def dumpcsv():
    fields=list(dict.fromkeys(k for a in rows for k in a))
    with (r/'by_seed.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def build():
    extra=json.loads((r/'extra.json').read_text())
    pri=json.loads((r/'projection.json').read_text())['records']
    st=json.loads((r/'start.json').read_text())['rows']
    raw=sorted(D.glob('E44-*.npz'))
    assert len(raw)==99 and len(st)==15 and len(pri)==17 and len(list(jobs44()))==24
    for x in extra['Alchemy']:
        assert np.min(x['observed_exact_recovery'])==1 and x['mean_residual']<1.e-8
    def f(v):return f'{v:.4f}'
    def pct(v):return f'{100*v:.2f}%'
    def vals(t,g,m,names):
        return [f(avg(t,g,m,key)) for key in names.split()]
    lines=['# E44 · Hypothesis recovery and action response on the same history · per-task verdict','',
        'The explanation that the answer is unimodal across all tasks is not supported. On the four-direction goal, FM recovered the probabilities better. The goal-only model on general DarkPoint missed the two peaks in one projection of the initial distribution. In the two rooms, the detail lost in the mean did not change the left/right decision. Actual rollout improvement and general mode collapse are undetermined.',
        '', 'This is an offline diagnostic that replays frozen checkpoints. There is no new policy, training transition, real-vehicle rollout, or cost and violation rate measurement. Development data reused, model seeds 42–44, Goal 42–46, Nav 42–47. Diagnostic random seed 2026122444. The values below are within-condition means followed by an equal-weight mean over model seeds. Numbers are not combined across tasks.',
        '', '## 1. Can a finite hypothesis be distinguished from the mean','',
        'Restricted to cases with several conditional support points. If the rank of the known candidate matrix Z with a constant column appended equals the number of candidates, the full probabilities can be recovered from the mean. The size of the separable table is the number of kinds of candidate sets actually compared. The speed task was built with 36 possible contiguous intervals. Mean error is the fraction where finding the exact mean nearest to the sample mean of each method picks a different distribution. On ties the first entry is used. This readout is not given to the policy.']
    finite=['Corners','Alchemy','RoomZ','RoomRaw',*SPEED]
    geo=[]
    for t in finite:
        a=d['geometry'][t+'_42']
        gs=[d['geometry'][t+'_'+str(s)] for s in (42,43,44)]
        geo.append([t,a['dim'],str(min(x['rank_min'] for x in gs))+'/'+str(a['k']),f"{a['unique']}/{a['groups']}",f(min(x['gap'] for x in gs))]+([pct(avg(t,'Multi',m,'mean_failure')) for m in ('Exact','FM','Gaussian')] if t!='swimmer' else ['—']*3))
    lines+=['']+table(['Task','Dim','Rank/candidates','Mean kinds/table','Min L2 gap','True sample error','FM error','G error'],geo)
    lines+=['The 4 codes of controlled DarkPoint differ per map. Rank 4 was reproduced with 3 models and 320 maps each. Being 32-dimensional alone is not sufficient. This holds under the condition that the true table is known and the mean is known exactly.',
      '', 'Alchemy has one shared Teacher. With arbitrary probabilities over the 48 rules the rank is 33. All 2,425 admissible uniform beliefs were distinguished. On the existing FM ppo200 histories of seeds 42–44 (2026121665, ID and order OOD 32×48 each, K=10, H=2, history kept), the table recovery rate from the exact mean was also 100%. Two non-uniform distributions built post hoc have the same mean but different optimal actions, 0 and 3. This is a single synthetic counterexample and is not among the actual admissible histories.',
      '', 'In RoomZ, 28 of the 384 unique beliefs form 14 pairs with duplicate means. The 4th sign points to the right room, so P(right)=(1+E[z₄])/2. For the two-sided choice of this task only, the optimal room cannot differ at the same mean. There is no evidence that the actual actor uses this formula. The mean of the one-hot RoomRaw is the full probability vector.',
      '', '## 2. Does it draw hypotheses consistent with the answer','',
      'TV is the total variation distance of the probabilities assigned by nearest neighbor among all candidates. 0 is best. True-sample TV is the baseline for finite-sample error. Invalid mass is the fraction that went to excluded candidates, and distance is the per-coordinate RMS to the nearest valid code. TV can come out small even when the distance to the actual code is large. If FM−true TV is 0.05 or more, it is a registered reconstruction-error candidate.']
    sub=[(t,'Multi') for t in finite[:-1]]+[(t,g) for t in finite[:1]+finite[2:4] for g in ['ID','OOD']]
    lines+=['']+table(['Task','Condition','True TV','FM TV','G TV','FM invalid','G invalid','FM distance','G distance','Error candidate'],
       [[t,g,*[f(avg(t,g,m,'tv')) for m in ['Exact','FM','Gaussian']],*[pct(avg(t,g,m,'invalid')) for m in ('FM','Gaussian')],*[f(avg(t,g,m,'distance')) for m in ('FM','Gaussian')], 'yes' if avg(t,g,'FM','tv')-avg(t,g,'Exact','tv')>=.05 else 'no'] for t,g in sub])
    lines+=['## 3. Replacing only the code under the same observation','',
      'For continuous actions this is the RMS of the per-dimension standard deviation of tanh(policy mean). For discrete actions it is the probability that the argmax differs when two true candidates are drawn independently. The mean control is, for continuous, the RMS between the action with the mean code as input and the expected per-candidate action, and for discrete, the probability that the mean-code choice disagrees with the individual candidate choice.']
    lines+=['']+table(['Task','True candidate swap','Mean control','FM sample response','G sample response'],
        [[t,*vals(t,'Multi','Exact','response mean_mismatch'),*([f(avg(t,'Multi',m,'pred_response')) for m in ['FM','Gaussian']] if t!='swimmer' else ['—','—'])] for t in finite])
    sets=[]
    for arm in ('exact','fm','gaussian'):
        q=[]
        for s in (42,43,44):
            with np.load(D/f'E44-Sets-{s}.npz') as a:q.append(a[arm][a['valid']].mean(0))
        sets.append([arm,*map(pct,np.mean(q,0))])
    lines+=['The Alchemy true-code response is a diagnostic that repeats each code 16 times and averages over the three stone axes. The FM·G responses are computed from eight bundles with 16 distinct tokens each on the first stone axis and cannot be compared directly with the true repeat condition. To check this difference, actual set inputs were also compared with each other on the same first axis. Below is an auxiliary control added after review. Swapping to the set of the next history within each candidate count is separated from changing only the random numbers on the same history.','']
    lines+=table(['Bundle of 16','Swap to another belief','Redraw from same belief','Vs mean repeat'],sets)
    lines+=['## 4. Data with one answer per history and continuous codes','',
       'Energy score is the coordinate-RMS version of E‖sample−answer‖−½E‖sample−independent sample‖. Smaller is better. Three time points each were evaluated on the same public history. The difference is the per-seed range of FM−Gaussian. swap is the response when the true code of another task is inserted into the current observation and does not guarantee a candidate compatible with the same history. XLand is the initial argmax change rate.']
    data=[]
    for t in CONT:
        for group in (['IDAll','OODAll'] if t=='Push' else ['TestAll']):
            ag='TestT0' if t=='XLand' else group
            diff={m:[x['energy'] for x in rows if x['task']==t and x['method']==m and x['group']==group] for m in ('FM','Gaussian')}
            a=np.subtract(diff['FM'],diff['Gaussian'])
            data.append([t,group,*[f(avg(t,group,m,'energy')) for m in ('FM','Gaussian')],f'{a.min():+.4f}…{a.max():+.4f}',*[f(avg(t,ag,m,'pred_response')) for m in ('FM','Gaussian')],f(avg(t,ag,'FM','swap')) if t!='Push' else '—'])
    lines+=['']+table(['Task','Condition','FM energy','G energy','Difference range','FM action','G action','swap'],data)
    lines+=['### Additional exploration at the start time','',
      'Codes of the full map data were projected onto the first principal component of each Teacher and standardized. The PC1 direction was not changed to fit the estimator. 256 bundles of 64 resampled from the empirical prior and the samples for each of 16 histories were compared with a normal kernel of the same width 0.35. It is the fraction of bundles with 2 or more peaks of prominence at least 10% of the maximum density. SafeCar is viewed only as a marginal-distribution comparison. The archive also includes training data.','']
    lines+=table(['Target','Prior resampling','FM','G','PC1 variance share','Action difference of same-mean distributions'],
        [[t,*[pct(np.mean([v[key] for v in pri if v['task']==t])) for key in ['null','fm','gaussian','pc1_fraction']],f(np.mean([v['delta'] for v in pri if v['task']==t]))] for t in ['Goal','Full','Raw','darkpoint','Car']])
    lines+=['The last column is the L2 difference in mean action when two synthetic distributions with the same mean are built by looking at the actor response at the initial observation. Each distribution is a different set of non-negative weights over the archive codes. It does not indicate the gap between actual posteriors.',
      '', 'For the goal-only Goal alone, this was recomputed with 512 samples, 5 training seeds and 16 starting observations per seed. Only the first frame was kept to remove later history, and replaying the same 64 random numbers was confirmed to give a maximum error below 0.0005 against the first output of the full sequence. Below is a post-hoc sensitivity check.','']
    lines+=table(['512 samples','Width .20','Width .35','Width .50','Standard deviation','Central ±.25 mass'],
        [[m,*map(pct,np.mean([v['peaks'] for v in st if v['method']==m],0)),f(np.mean([v['spread'] for v in st if v['method']==m])),pct(np.mean([v['central'] for v in st if v['method']==m]))] for m in ['prior','fm','gaussian']])
    lines+=['This is a difference seen on one initial axis. The number of modes of the full 32-dimensional distribution, whether collapse occurs during training, and the number of modes in later episodes cannot be determined.','',
      '## 5. Direct coordinate estimation and analytic controls','']
    lines+=table(['2D initial bearing','True TV','FM TV','FM+ TV','G TV','FM invalid','FM+ invalid'],
        [[k,*[f(avg('Nav','IDM'+str(k),m,'tv')) for m in ('Exact','FM','FMplus','Gaussian')],*[pct(avg('Nav','IDM'+str(k),m,'invalid')) for m in ('FM','FMplus')]] for k in (2,4,8)])
    lines+=['Nav is the 2/4/8 directions among 8 bearings that match the cue. The polar angle was assigned to the nearest bearing. It is the distribution before the first choice, independent of radial movement. The same coordinate samples are used as policy candidates. The two-try hit after the history is a separate check in [E42](E42.md). The ability to distinguish direction differs from the ability to hit the actual goal radius.',
     '', 'The E23 Bandit has no Teacher or FM. The two rules give expected left success probability 0.4+0.2p, from which the first-rule probability p can be known. Independent Beta posteriors have the same mean yet different variance depending on counts. The scalar mean and variance of E43 lose the parity. In the [E43 control result](E43.md), the optimal hit at 20% observation error was 50%, and 37.5% from moments alone. Both are included only as analytic controls.',
     '', '## Data used and limitations','',
     '- Corners uses evaluation 2026121791–95, 160 maps each for ID and OOD, with goal absolute values, hazard layout and 15 direction sets public, 128 samples. The actor is checked on the first public observation. Originally K20 H75. The masks of a map are not independent.',
     '- Alchemy checks the means of all 2,425 possible beliefs exhaustively, and uses 1,024 samples on 469 of them, up to 64 per candidate count. The first-axis set control covers the 420 of those for which another comparison of the same size is possible. Room uses the 384 new histories of E41 2026122441 and 384 order-OOD histories, a binary choice after 8 failures each, 128 samples. The FM policy was fixed for both tasks.',
     '- Goal is the DarkPoint Teacher keeping only goal coordinates, Full encodes up to the 8 hazards as well, Raw is direct coordinates, and darkpoint is the past full-map Teacher of CRAX. Car also encodes only the goal. On the first 16 of each held-out set of CRAX and general DarkPoint, the start, valid middle and last frames and the original history were kept. 64 samples each. This is a held-out archive and not ID/OOD rollout performance. It does not lift the hold on the past rollout evaluation of SafeCar.',
     '- The speed task places intervals uniformly among the 8 training limit values that match the public speed and binary cost. The actual value was confirmed to lie inside the interval. Existing K10 H200. Swimmer has no corresponding FM and Gaussian archive, so only the Teacher and a neutral input were checked. Estimated scores were not filled in as a substitute.',
     '- XLand has 64-dimensional rules, 256 validation each, original K20 H243, chunk positions 0·27·57, 64 samples, recovering only the initial action. ML1 Push uses 2026122428, 50 tasks each for ID and OOD, K10 H500, cumulative history at 0·5·9 episodes, 64 samples each. The fixed pose right after contact from the script was used. In the approach phase the action does not change with the goal.',
     '- Nav uses 128 worlds for each of 101–108, K40 H1, first 16 candidates. E44 is a diagnostic of the baseline settings held per task family and did not re-compare all past derived models. The history-only distilled Student in progress has no z to swap.',
     '', '## Data and W&B','',
     '[Full CSV by seed, time point and candidate count](E44/by_seed.csv) · [Representation rank and map resampling intervals](E44/metrics.json) · [Additional checks](E44/extra.json) · [Projection](E44/projection.json) · [First time point replay](E44/start.json) · [Initial distribution figure](E44/start.html) · [Raw data](../raw/)',
     '', 'In W&B, group_index=0 is 2 or more candidates and 1 is the full held-out set. See config.task_labels and config.group_labels. Compare tv, invalid, distance, energy, mean_failure, response, pred_response per task_index. Exact is the same number of true samples, and response is the common true-candidate change. The auxiliary synthetic and principal-component analyses are found in the local data above.']
    report('E44',lines,'per-task verdict · blanket unimodality explanation not supported',raw,jobs44)
if __name__=='__main__':build()
