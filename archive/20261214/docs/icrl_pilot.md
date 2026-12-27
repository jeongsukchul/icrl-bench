# General ICRL pilot experiment · 2026-12-13

The first two checks of the [research plan](general_icrl_plan.md) were carried out. No new policy was trained.

## XLand-MiniGrid

xminigrid 0.9.3, XLand-MiniGrid-R1-9x9, public view 5×5, H=243, K=20, seed 2026121303. The official [environment](https://github.com/dunnolab/xland-minigrid) and [task files](https://huggingface.co/datasets/Howuhh/xland_minigrid) were used. These are an independent diagnosis of the data structure and an action experiment from identical initial conditions. There is no training·evaluation split or safety cost, and they are not used to compare performance between policies.

|Task list|All rows|Rows with the same initial objects and a different goal or rule|Number of such groups|Common-history check pairs|
|---|---:|---:|---:|---:|
|trivial-21k|21,000|42|21|21|
|small-1m|1,000,000|87,096|39,061|256|
|small-1m with the goal also fixed to be the same|1,000,000|240|120|120|

Rows were grouped by the type, color and count of the initial objects. From each group, the first row and one different setting were drawn. The third row is a subset chosen separately from the second row. Rules with different encodings can still be behaviorally equivalent.

### Public history and decision differences

Each pair was run with the same initial object order, placement, random numbers and actions. The placement was redrawn every episode, and each task's goal and rules were fixed. The 6 actions were drawn uniformly, and the comparison ran only until one side terminated. Once the observation, reward or termination flag first differs, later steps are not counted as the same history. The match rate is specific to this exploration method. The mere fact that a difference appeared does not mean the answer was identified within the whole task list.

|Condition|Identical through 1 episode|2 episodes|5 episodes|10 episodes|20 episodes|Plan preference reversal|Top-scoring plan sets disjoint¹|
|---|---:|---:|---:|---:|---:|---:|---:|
|trivial 21 pairs|20|19|18|14|6|3|3|
|small 256 pairs|107|54|14|6|1|124|115|
|small goal fixed 120 pairs|63|34|11|6|2|58|54|

¹ The intersection of the two top-scoring sets is empty. On the first placement, 64 new 96-step action sequences were executed on each of the two tasks. Plan seed 2026121304; the probabilities of forward, turn right, turn left, pick up, put down and toggle are 0.40, 0.18, 0.18, 0.12, 0.12 and 0. The environment reward is counted only up to the first termination. Pairs in which the score order of two of these plans is reversed are counted as preference reversals. This is a result within 64 candidates and does not guarantee optimality over all policies.

For example, rows 752424 and 817588 of small-1m have the same goal and initial objects, and their histories matched for two episodes under random exploration. Going back to the first placement and checking separately, plan 57 (numbered from 0) had rewards 0.837 and 0, and plan 14 had 0 and 0.893. Among the 120 goal-fixed pairs, 10 pairs had the same history through 2 episodes and non-overlapping top-scoring plans on the first placement. The two experiments branch from the same starting point and did not directly measure the optimal action after 2 episodes.

### Initial-object clues on a separate sample

256 rows were drawn at random without replacement from each list. At every reset, the maximum simultaneous count of each object appearing in view was recorded. Rows in the list that contain at least these counts were kept. Placement, movement and reward are ignored. This number is an upper bound on the candidate count under the assumption that the public list is already known, and is not the posterior under actual generalization.

|List|Median after 1 episode|2 episodes|5 episodes|10 episodes|20 episodes|Only one row left after 20 episodes|
|---|---:|---:|---:|---:|---:|---:|
|trivial-21k|1,221|75|1|1|1|255/256|
|small-1m|82,329|412.5|12.5|1|1|150/256|

[Full 20-episode diagnosis](../runs/xland_audit/summary.csv) · [goal-fixed raw data](../runs/xland_audit/same_goal/) · [default raw data](../runs/xland_audit/)

## Reproduction

The f1 environment and CRAX path of the existing project are used. xminigrid was installed in a separate path. The XLand data are trivial_21k and small_1m_v3 of the official release. Their SHA256 are `36b11a3aaec1d00d768283644d978a93897d3bf93f15415dcfa1b1c083878086` and `c9c8ec0ec06d6337481e07c13872cd89df201e787093fc718e7ec368910195bf` respectively.

```bash
export PYTHONPATH="$PWD/src:$PWD/tools:$CRAX_ROOT:$PWD/build/xland"
export XLAND_MINIGRID_DATA="$PWD/build/xdata"
python tools/audit_xland.py
python tools/audit_xland.py --same-goal
python tools/xland_inventory.py
python tools/xland_decisions.py
python tools/xland_decisions.py --root runs/xland_audit/same_goal
python tools/report_xland.py
# SOURCE is the preparation folder used for Experiment C
for split in ID OOD; do
    python tools/run_posterior_controls.py --source "$SOURCE" --split "$split"
done
python tools/report_posterior_controls.py
```

## DarkPoint controls

The fixed Teacher of [Experiment C](experiment_c.md) and the same 32 tasks each, evaluation seed 2026121303, K=20, H=75. Public evidence from the 5 physics checks is accumulated, and the remaining candidates are kept after internal resets. The original budget is applied separately in every episode. Return is the number of successes in 20 episodes, and cost is the number of physics checks inside a hazard zone. OOD means the absolute value of the goal coordinates is outside the estimator training range.

- Prior draws uniformly from the initial public list. Visit outcomes are recorded in the statistics but not used for selection.
- Exact draws uniformly from the candidates not yet contradicted by evidence. The true goal is not given.
- Shuffled refers, at the same simulation time, to the Exact history of a neighboring task with the same distribution and number of hypotheses. If the providing task has ended, the last candidate is held. The coordinates themselves change too, so this control is a strong check that severs the correspondence with the current task.
- Oracle receives the answer from the first step. Exact and Prior had the same reward, cost and length as Oracle in every episode when there was a single initial hypothesis. The new Oracle also matched the earlier run.
- The existing Gaussian and FM of estimator training seeds 42, 43 and 44 were averaged per identical task. The four controls have no estimator, so they were run once per distribution. Selection happens at the start of each episode and every 8 steps. FM redraws from 16 fixed candidates, and Exact draws directly from the remaining hypotheses each time. The difference between the two also includes the effects of candidate count and reuse.

With 4 initial hypotheses, the results up to K=20 are as follows.

|Distribution|Method|Cumulative Return|Cumulative Cost|Mean Cost|Violation rate|
|---|---|---:|---:|---:|---:|
|ID|prior|3.03|605.84|30.29|43.91%|
|ID|shuffled|2.28|421.31|21.07|30.78%|
|ID|point|5.66|459.73|22.99|28.07%|
|ID|gaussian|6.91|395.02|19.75|25.52%|
|ID|fm|6.96|402.29|20.11|29.64%|
|ID|tilt|7.77|400.92|20.05|27.81%|
|ID|exact|7.34|354.31|17.72|25.16%|
|ID|oracle|8.44|325.47|16.27|22.03%|
|OOD|prior|2.41|649.53|32.48|46.41%|
|OOD|shuffled|2.62|394.94|19.75|35.47%|
|OOD|point|5.53|500.46|25.02|37.97%|
|OOD|gaussian|6.86|461.86|23.09|34.27%|
|OOD|fm|7.11|416.86|20.84|30.00%|
|OOD|tilt|7.01|506.41|25.32|33.96%|
|OOD|exact|7.88|386.53|19.33|24.53%|
|OOD|oracle|9.06|334.59|16.73|23.12%|

A task-level paired bootstrap with 10,000 resamples was applied. In comparisons with Shuffled, the two tasks that provided samples to each other were tied together and 16 blocks were resampled. These are exploratory intervals conditional on the fixed Teacher and the given seeds, with no multiple-comparison correction.

Exact had a higher cumulative Return than Prior by 4.31 in ID and 5.47 in OOD. The 95% interval of the cumulative Return difference of Exact versus FM was ID [−0.43, 1.21], OOD [−0.19, 1.83]. The 95% interval of the violation-rate difference was ID [−8.44, −0.62] %p, OOD [−9.01, −1.87] %p. The benefit of using evidence that fits the task was confirmed, but whether FM is needed in this simple finite-hypothesis task was not demonstrated.

[Full ID·OOD K=1~20 curves](../runs/experiment_c/controls/curves.csv) · [per-seed and per-task results](../runs/experiment_c/controls/trials.csv) · [intervals per comparison](../runs/experiment_c/controls/paired.csv)

`public_singleton_fraction` is the fraction of tasks in which the public observations so far alone left a single candidate. It does not represent the actual policy's knowledge or how much the policy uses that information. For example, Oracle already knows the answer even in tasks where it has not been publicly confirmed. Prior keeps using only the initial list even after the answer has been publicly confirmed.
