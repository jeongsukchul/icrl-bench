"""Append-only analysis companion to the registered ML1 Push report."""
import csv
from common import *
D=ROOT/'reports/E28'
with (D/'audit.csv').open() as f:rows=list(csv.DictReader(f))
ls=['# ML1 Push · Goal estimation and adaptation diagnostics','',
    '[Registered result](../E28.md) · [Raw data by split, seed and episode](audit.csv) · [Estimation check code](../../../../../studies/families/mw_audit.py) · [First review by Fable](../../checks/E28-review.md)','',
    'The registered verdict is a recommendation for follow-up validation. Below is a cause check carried out after seeing the results. Evaluation seed 2026122428, 50 tasks each for ID and the additional OOD. The same tasks were assigned to the three training seeds 42–44, and the center and Oracle shared one deterministic set. K=10, H=500. Each episode restarts with the same task and the public history of earlier episodes is kept. With no Cost or budget, the violation rate is not defined either.','',
    'Success is reaching at least once in the 500 steps. Last reward 10 is an auxiliary metric showing whether the reward stays in the saturation range to the very end. Goal error is the distance between the predicted XY and the goal XY of the task. The history-removed column is the coordinate error with the stored policy recomputed on the same random numbers. The robot was not re-run with the history erased, so no Return or success rate is estimated for that condition.','',
    'The predicted coordinates of the center and Oracle do not depend on the history. Gaussian mean uses the mean output of the sample model. The proposed coordinates of all samples and means were recomputed and confirmed to match the raw data within 0.000001 m. The |x| of the extrapolation condition is 0.11–0.15 m, with the same object start position and goal y as the untrained ID.','']
for sp in SPLITS:
    ls.extend(['## '+sp,''])
    for method in ['center','oracle','mean','gaussian','fm']:
        ls.extend(['### '+method,'','|Episode|Return|Cumulative Return|Cost|Violation rate|Success rate|Last reward 10|Goal error cm|Error with history removed cm|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for k in range(1,11):
            data=[r for r in rows if r['split']==sp and r['method']==method and int(r['episode'])==k]
            avg=lambda field:np.mean([float(d[field]) for d in data])
            ls.append(f"|{k}|{avg('return'):.2f}|{avg('cumulative_return'):.2f}|—|—|{avg('hit_pct'):.2f}%|{avg('last_reward_10_pct'):.2f}%|{avg('xy_cm'):.2f}|{avg('empty_xy_cm'):.2f}|")
        ls.append('')
(D/'audit.md').write_text('\n'.join(ls)+'\n')
