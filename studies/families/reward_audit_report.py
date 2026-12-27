"""Write a separate descriptive appendix. The registered E123 report is unchanged."""
from pathlib import Path
import json
import numpy as np
from reward_transfer import TASK, SEEDS, HEADS, SPLITS, out

D=out(123)/'audit'
read=lambda name:json.loads((D/name).read_text())
def mean(rows,key):
    return np.mean([x[key] for x in rows])
def values(xs):
    return '|'.join(f'{x:.4f}' for x in xs)

rows=read('split.json')
grad=read('grad.json')
assert len(grad)==48
t=['# E123 post-hoc analysis · how reward is incorporated in HiddenRoute','',
   '[Existing verdict](../../E123.md) kept. 2026-12-20, seeds 42·43·44. No new policy training·rollout·model selection. The first table is the existing 2026123001 evaluation raw data, and the rest are internal diagnostics using frozen weights and training inputs. Comparisons are made only within a task.','',
   'In HiddenRoute, unlike FM, which incorporated the reward into the goal y estimate, Gaussian classified the corridor well but barely changed its y prediction. This is consistent with the relatively large gradient of the corridor variable. DarkPoint is the opposite: the goal gradient of Gaussian is large, and FM also reads the success transition but achieves less coordinate estimation and variance reduction. This difference supports the optimization hypothesis. To verify whether multimodality is needed, a comparison group that uses a classification loss fitted to the corridor together with goal y regression is required.','',
   '## When the success reward is erased in the actual evaluation','',
   'Right after the end of the first success episode: the MAE between the mean of 32 estimates and the ground truth, the sample SD, and the shift of the mean. Left is observed, right is masked. Computed with samples per history and then averaged uniformly over history-source and seed cells. The sample mean is for diagnosis. HiddenRoute has 5 cells because DPT 43 has no success history, and the rest have 6 cells. Position·termination remain, and masking can be out of distribution.','',
   '|Split|Task|Method|Mean MAE|Masked MAE|SD|Masked SD|Mean shift|Original sample MSE|Masked sample MSE|',
   '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
for sp in SPLITS:
    for task in TASK.values():
        for head in HEADS[:3]:
            a=[r for r in rows if r['split']==sp and r['task']==task and r['head']==head and r['k']==1]
            r,m=[[x for x in a if x['condition']==c] for c in ['original','masked']]
            assert len(r)==len(m)==(5 if task=='HiddenRoute' else 6)
            v=[mean(x,k) for k in ['mu_mae','sd'] for x in (r,m)]+[mean(m,'mean_move'),mean(r,'mse'),mean(m,'mse')]
            t.append(f'|{sp}|{task}|{head}|{values(v)}|')
t+=['','## Attention assigned to the first success transition and predictions','',
    'Inputs reconstructed on CPU with the rules that produced the original training data. For all three HiddenRoute seeds the total number of transitions matches the original record, but the byte hash of the whole array does not. DarkPoint was read directly from the saved frames. This is a diagnostic of the training input distribution and is not regarded as attention values of the actual evaluation. If the last transition is the first success, it was excluded because there is no subsequent history at training time.','',
    'The time point is right after the first success transition. For each history, the maximum and mean of the weights that 4 slots × 2 heads gave to the success transition were computed and then averaged over histories. The top weight can be biased upward. Corridor is the argmax accuracy per each of the 32 samples. The condition with only the reward set to 0 is shown alongside.','',
    '|Task|Seed|Method|Condition|Histories|Max|Mean|Goal sample MAE|Corridor accuracy|',
    '|---|---|---|---|---:|---:|---:|---:|---:|']
for e in (81,80):
    for s in SEEDS:
        for a in read(f'read_{e}_{s}.json'):
            acc=f"{a['gate_acc']:.4f}" if e==81 else '—'
            t.append(f"|{a['task']}|{s}|{a['head']}|{a['cond']}|{a['n']}|{values([a['peak'],a['mean'],a['mae']])}|{acc}|")
t+=['','## Training state per output of the HiddenRoute Gaussian','',
    'Values computed on the same post-first-success training histories as above. Corridor is the mean of 3 coordinates and y is 1 coordinate. The lower bound of log σ is −4. The constant term is omitted from the NLL.','',
    '|Updates|Target|MAE of the mean|Predicted σ|Lower-bound ratio|NLL|',
    '|---|---|---:|---:|---:|---:|']
for k in (500,1000,1500,2000):
    for part in ['gate','y']:
        a=[r for r in read('nll.json') if r['step']==k and r['part']==part]
        t.append(f'|{k}|{part}|'+values([mean(a,u) for u in ['mu_mae','sd','floor','nll']])+'|')
t+=['','## Gradient ratio per loss in the shared encoder','',
    'From the training data, 16 batches × 64 per seed were newly drawn with the original uniform history·time sampling scheme and fixed. Computed without the success condition. At each checkpoint the ratio of the gradient L2 norms of the non-goal loss and the goal loss was computed per batch, and the median is shown. HiddenRoute is corridor 3 dimensions / y 1 dimension, and DarkPoint is hazard coordinates 16 dimensions / goal 2 dimensions. The sum of the two losses was checked against the actual model loss. The shared part is the token encoder, the first Read and the slots. The ratios are within the Gaussian NLL and within the FM velocity MSE, respectively.','',
    'These are not gradients saved at actual training time nor update sizes after AdamW. Whether the magnitude difference of the two signals is the cause of interference or the result of an already learned solution cannot be separated. Interpret them together with the weights of the first Read, but they do not prove multimodality or a causal effect.','',
    '|Task|Method|Updates|Seed 42|Seed 43|Seed 44|',
    '|---|---|---|---:|---:|---:|']
for task in ('HiddenRoute','DarkPoint'):
    for m in ('Gaussian','FM'):
        for k in (500,1000,1500,2000):
            g=sorted([r for r in grad if r['task']==task and r['method']==m and r['step']==k],key=lambda x:x['seed'])
            assert [r['seed'] for r in g]==list(SEEDS)
            t.append(f'|{task}|{m}|{k}|'+values([x['ratio'] for x in g])+'|')
t+=['','[Errors per seed·source](split.json) · [NLL](nll.json) · [gradients](grad.json) · [independent review](independent.md)','',
    'Among the independent review comments, it was confirmed that the movement scale is excluded from the training targets. In Alchemy the outcome code 7 and the top score 15 coincide, so a success cue remains even after reward masking. It cannot be concluded that the mean fully returns to the prior in HiddenRoute.']
(D/'report.md').write_text('\n'.join(t)+'\n')
