# DarkPoint experiment priorities · 2026-12-14

[Paper hypothesis](icml2027_story.md) · [existing evaluation](icml2027_curves.md). This is a design proposal, separate from run scheduling. The first goal is to separate the effects of inference, hypothesis retention and action execution in a Student that uses only public observations and z. Deep Sets and other environments are on hold.

## 1. Diagnosis with the existing z32 checkpoints

- The baseline is strict FM Sample. Check on common inputs that the path which first picks an index among the same 16 noises and integrates only that one matches the existing integrate-16-then-select. Changing particles to 1 in the existing config does not implement this by itself.
- Evaluate (latent re-inference interval, noise index re-selection interval) at (8,8), (1,8), (1,1), (1,episode). Index random numbers are matched per task, episode and refresh time. A new sample is allowed at a physics reset, and the task history is kept. z can move under (1,8) too.
- Feed the same Student the true Teacher z, standardized as in training, and z shuffled across tasks. The input distribution changes, so this evaluation is a sensitivity diagnostic. Judging the policy's execution ability requires a separate comparison with a Student trained from scratch on the true z.
- Verify on the complete seeds first, and re-check promising intervals with training and evaluation matched to that rule. Record z movement over time, action change at the same observation, first reach, and chances to succeed again after reaching.

## 2. Control experiments to run in parallel

- In the controlled environment, compare GMM and exact discrete sampling at M=1,2,4 with the same Teacher, hypotheses, number of samples and refresh period. Add a condition where everything uses the exact code once a single candidate survives. If GMM gives the same gain, focus on the value of multiple hypotheses.
- For the general-environment Teacher, train z16 first and verify it on the same placements as z32. If risk and goal reach hold, try z8. When the Teacher changes, regenerate the training and validation z with that Teacher and recompute the standardization statistics. PCA is a reference for choosing the dimension.

## 3. Masked Context FM

- The first comparison uses the same z32 Teacher, archive, split, evidence, SCARED input and refresh rule. Compare the existing Summary FM, attention read once, and attention read at each of the 16 Euler steps. Each query can see only the current public observation and complete past transitions.
- On unused tasks, separately before and after the first discovery of the goal, measure posterior energy score, Teacher action imitation error, actual reach and wall time. If the improvement reproduces, compare with Token Gaussian. If reading once is enough, avoid the extra cost of repeated attention.
- The existing controlled inputs have an exact mask. The ability to eliminate hypotheses from history is verified in the general environment and in a separate condition with the mask hidden.

## 4. Long training

Keep the existing full-budget SCARED, strict Point·Gaussian·GMM·FM Sample, and history+FM Sample first. h+z is an auxiliary comparison. New 30M training starts from the settings that passed verification. Match 30M total transitions and UTD 64, and record the Teacher preparation cost and Student transitions separately. Distinguish Student seeds that share the existing Teacher and estimators from independent full-training seeds.

The existing evaluation seed 2026121001 and 32 tasks per split are exploratory. For the final comparison, at least 256 separate unused tasks each for ID and OOD and at least 3 independent training seeds are recommended. K=20, H=75, history kept within a task. Record per-k Return, Cost and violation rate, cumulative Return and Cost, cumulative mean Cost, and the cumulative fraction of episodes over budget. Compare Return in the common range that satisfies the constraint.
