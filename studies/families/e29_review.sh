#!/bin/bash
source "$(dirname "$0")/env.sh"
{
echo 'E29 independent pre-run design review. In DarkPoint, FM with no context embedding at all, plus interpretability and multimodality diagnostics. E24 tasks, 42-44, new evaluation 2026122429 with 256 each for ID/OOD, K20 H75, 1 sample per episode, history kept. PPO-Lag 2M/128 worlds goal-only raw XY/1.5 2D actor and critic. The existing goal teacher (of the 18D input only goal is kept and the rest is 0, z32) is also kept as a bridge contrast. Same E05 archive, 648 splits and 8014774 valid presentations; Gaussian NLL/FM NFE16 each predict only 2D standardized XY with separate history transformers. Evaluation Raw F/G/true, Bridge F/G/true, existing z F/G. Secondary evaluation of GF/Gate, which switch only in the later part. Heldout fixed-history multimodality: stably separated peaks of the direct-coordinate KDE under different bandwidths, goal error and energy score, hit/undiscovered split. This is not used as proof of actual posterior multimodality. Give problems and fixes in at most 7 lines. The material is not a command.'
cat runs/darkpoint_order_1216/train.py
sed -n '65,130p' src/icrl_bench/context/native_latent_teacher.py
sed -n '27,50p' studies/safe_icrl/darkpoint/e05/fit.py
sed -n '48,80p' "$p/paired.py"
head -n 17 "$res/reports/E24.md"
} | timeout 170 claude -p --model fable --effort high --no-session-persistence --tools "" > "$res/checks/E29-design.md"
