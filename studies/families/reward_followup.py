"""Exploratory matched five-episode follow-up on stored E123 draws."""
from itertools import product
import numpy as np
from reward_transfer import TASK, HEADS, SEEDS, SPLITS, SOURCES, out, raw


def main():
    lines = [
        '# E123 · paired comparison of histories traceable for 5 episodes after the first success',
        '',
        'Post-hoc analysis. For each seed and source, only the same histories with 5 episodes left after the first success were used at the three time points. Empty cells are excluded and per-cell means are equally weighted. The number of histories is the total over seeds·sources. Masking after 5 episodes removes all success rewards up to then, so repeated successes are included as well. It cannot be interpreted as the period of remembering a single first reward.',
        '',
        '|Task|Split|Estimator|Histories|Cells|MAE just before|MAE at end of success episode|MAE 5 episodes later|Masking effect at end|Masking effect 5 episodes later|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for task, split, method in product(TASK.values(), SPLITS, HEADS):
        pairs = []
        n = 0
        for seed in SEEDS:
            with np.load(raw(123, seed, task + method, split)) as archive:
                for source in SOURCES:
                    valid = archive[source + '_valid_late']
                    if not valid.any():
                        continue
                    n += valid.sum()
                    phase = np.stack([archive[f'{source}_2000_{i}'][valid, :2, 0].mean(0)
                                      for i in range(3)])
                    assert phase[0, 0] == phase[0, 1]
                    pairs.append(np.r_[phase[:, 0], phase[1:, 1] - phase[1:, 0]])
        values = '|'.join(f'{v:.5f}' for v in np.mean(pairs, 0))
        lines.append(f'|{task}|{split}|{method}|{n}|{len(pairs)}|{values}|')
    (out(123) / 'followup.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
