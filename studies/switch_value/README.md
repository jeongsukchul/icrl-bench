# A single policy switch · E13–E16

Per-experiment reports · Pre-run plan · Alchemy follow-up plan

E13.py, E14.py and E15.py start from the history of the first 5 episodes and evaluate staying and a single switch separately. E16.py generates two Alchemy candidates with new random numbers. Model weights are frozen. Because the preserved versions of the source and simulator needed differ by runner, device.sh selects the project's existing environment. This script proceeds only when the V100 is free and both locks are acquired. The DarkPoint evaluation that failed at first is preserved in attempt1 and excluded from the final comparison.

## Verifying with already saved data

The selection probabilities and tables can be recomputed from the saved per-branch raw data with the commands below. Use the Python of the f1 environment from the icrl-bench root. The following commands do no training, rollouts or external uploads.

```bash
python -m unittest discover -s studies/switch_value
python studies/switch_value/score.py E13 E14 E15
python studies/switch_value/audit.py E13 E14 E15
python studies/switch_value/chemistry.py
python studies/switch_value/info_score.py
python studies/switch_value/secondary.py
python studies/switch_value/report.py E13 E14 E15 E16
```

- The first dimension of the raw arrays is stay, then switch. In the per-seed, per-split npz of each output directory, prob is the method × task switching probability. Discrete success and violation are computed first and then the expectation is taken. Ties are split evenly and random 25% gives each task 0.25.
- ID and OOD are kept separate. XLand rule IDs and DarkPoint scenarios do not overlap with the development ones. Alchemy uses separate development and evaluation random numbers for the same rules, and in order OOD keeps the same axis frequencies as the evaluation random numbers.
- In E13, both policies update their caches along the actual path. E14 puts the identical FM policy in the place of the second policy with aa_xland.py on a representative development seed and compares against the original evaluation arrays. The additional identity check of E15 was done when generating E16 by filling even the second slot of the original development branch with identical weights.
- report.py checks the hashes and row counts of the verified raw data and updates the completion list. record.py logs to local W&B and verifies by reading back. notify.py notifies new completions through the delivery ledger only when it matches the previously bound chat.
