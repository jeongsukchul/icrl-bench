#!/bin/bash
source "$(dirname "$0")/env.sh"
{
 echo 'Correction E30: user meant FULL 18D raw context, 2D goal and 8 hazards XY, no context embedding at all. Prior XY experiment is paused separately after correction. Design sanity check in English in 5 lines. DarkPoint. Main direct raw c=layout.reshape(18)/1.5. No task encoder for actor, values or FM/G. PPO-Lag 128 worlds, 2M per seed 42–44. Same transformer history trained with exact 8,014,774 valid example cap each FM Euler16 and diagonal Gaussian on identical archive split. Same raw FM distribution moment Gaussian control and true 18D teacher. Secondary baseline old raw_sXX/teacher encodes full 18 into 32; fit ZF/G with matching data and bridge. ID/OOD 256 K20 H75 retained same worlds 2026122430. Hidden hazards exchangeability, primary native order. Unordered Hungarian matching plus goal error, overlap/collision plausibility diagnostics. Report mode counts in goal marginal separately from full context. Check concerns.'
 cat runs/darkpoint_order_1216/{train.py,context_inputs.py}
 head -50 src/icrl_bench/envs/scared.py
 sed -n '112,132p' src/icrl_bench/context/native_latent_teacher.py
} | timeout 175 claude -p --model fable --effort high --no-session-persistence --tools "" > "$res/checks/E30-design.md"
