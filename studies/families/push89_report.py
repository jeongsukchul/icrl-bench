"""Summarize observational diagnostics without modifying E89 verdicts or evaluation arrays."""
import pandas as pd
import numpy as np
from common import ROOT
D=ROOT/'reports/cross_task_audit'
p=pd.read_csv(D/'push_phase.csv')
x=pd.concat([pd.read_csv(D/f'push_replay{s}_full.csv') for s in [42,43,44]])
assert len(x)==150 and not x.duplicated(['seed','task']).any()
assert set(x.split)=={'OOD'} and set(x.method)=={'ASTEROID'}
x['xy']=x.near_steps>0
x['height']=x.push_ready_steps>0
x['error']=abs(x.R-x.archived)
for s,g in x.groupby('seed'):
    ref=np.load(ROOT/f'raw/E89-{s}-ASTEROIDFull-OOD.npz')
    np.testing.assert_allclose(g.archived,ref['reward'][:,0])
    x.loc[x.seed==s,'same_success']=g.success.to_numpy()==ref['success'][:,0]
l=['# ASTEROID Full on Push · post-hoc diagnostic of the existing policy','',
   '[Original evaluation](../E89.md) · [E91 contrast](../E91.md) · [actions per archived history](push_phase.csv) · [Fable review](../../checks/E113-brief.md)','',
   'Training 42·43·44, evaluation 2026122461, 50 tasks each for ID/OOD, K=10 H=500, public history kept between episodes. Cost and budget undefined. The overall scores keep the existing GPU evaluation values.','',
   '|Seed|ID cumulative Return / success rate|OOD cumulative Return / success rate|OOD completions/500|','|---|---:|---:|---:|']
for s in [42,43,44]:
    cells=[]
    for sp in ['ID','OOD']:
        f=np.load(ROOT/f'raw/E89-{s}-ASTEROIDFull-{sp}.npz')
        cells.append(f"{f['reward'].sum(1).mean():.1f} / {100*f['success'].mean():.2f}%")
    l.append(f"|{s}|{'|'.join(cells)}|{f['success'].sum()}|")
l+=['','## How far did the hand get in the first episode','',
   'Only the first episode was replayed on CPU with the same 50 OOD initial states and models as the saved GPU evaluation. It overlaps with the 8 preliminary checks, so they are not summed. The Sawyer target point is −5 mm in the x direction from the puck center. An XY error within 2 cm counts as aligned, and a height error within 4 cm at the same time counts as the push pose. The value is the number of trajectories that reached it at least once within about 500 steps. It differs from whether actual contact occurred.','',
   '|Seed|XY aligned|Push pose|Replay success|Success verdict match|Return absolute difference median / max|','|---|---:|---:|---:|---:|---:|']
for s,g in x.groupby('seed'):
    l.append(f'|[{s}](push_replay{s}_full.csv)|{g.xy.sum()}/50|{g.height.sum()}/50|{g.success.sum()}/50|{int(g.same_success.sum())}/50|{g.error.median():.5f} / {g.error.max():.2f}|')
l+=['',f'Out of 150 episodes in total, XY aligned {x.xy.sum()} times and push pose {x.height.sum()} times. The push pose and episode success were recorded together in {int((x.height & (x.success==1)).sum())} cases. The median number of XY-aligned steps for seed 44 is {x[x.seed==44].near_steps.median():.1f}/500. The time order of the first pose entry and success cannot be told from this aggregate. Numeric differences of the CPU replay can accumulate along continuous-control trajectories. This diagnostic does not establish the cause of failure in the following 9 episodes.','',
    '## Command error under the same observation and history','',
    '5 held-out tasks of E61, 10 episodes × 16 time points, 800 queries per seed. DPT·ASTEROID were applied to the archived exploration trajectories. The expert action labels were compared with the Sawyer implementation. MSE is the mean over the four action axes. The opposite-direction ratio is the share of queries, among those where the magnitude of the expert XY command exceeds 0.1, whose two-vector inner product is negative.','',
    '|Seed|Model|Approach MSE|Descent MSE|Push MSE|Vertical command in push / expert|Push XY opposite direction|','|---|---|---:|---:|---:|---:|---:|']
for (s,m),g in p[p.model.isin(['DPT','ASTEROID'])].groupby(['seed','model']):
    g=g.set_index('phase')
    a=g.loc['push']
    l.append(f"|{s}|{m}|{g.loc['approach','mse']:.3f}|{g.loc['lower','mse']:.3f}|{a.mse:.3f}|{a.uz:+.3f} / {a.target_uz:+.3f}|{100*a.opposite_xy_rate:.1f}%|")
l+=['','Even on the same data the two policies differ in collection distribution. The training histories of DPT are generated in the same way as these diagnostic demonstrations. ASTEROID uses Student histories after the first-stage expert histories. Even if DPT predicts precise actions on those demonstrations, there is no guarantee that it can produce the push pose by itself.','',
    '## Interpretation and limitations','',
    'The public observation contains the hand and puck coordinates. The Sawyer approach and descent rules do not use the goal. Errors in those stages are therefore hard to explain by a failure of hidden-goal estimation alone. The direct history policy uses width 32, two cross-attention layers, continuous tanh and MSE. ASTEROID executed 880k transitions but uses only the 160k of the last episode of each stage as candidate labels. 4k×64 samples in total. The share of training labels in the push pose was not saved.','',
    'The hypothesis that hard poses are scarce in the training data or that the policy depends excessively on the history has not been verified yet. E91 changed, besides the goal code, the hand·puck relative coordinates, the controller structure and the labels together. Without a check that varies only the input with the same controller and identical data, the cause cannot be attributed to a single factor.','',
    'The reproduction files are studies/families/push89_audit.py, push89_replay.py SEED --full, and push89_report.py.']
(D/'push.md').write_text('\n'.join(l)+'\n')
