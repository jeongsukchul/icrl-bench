"""Independent arithmetic checks for the registered pair contrast.

Keep conditional bootstrap intervals exploratory. The unit is a reflected pair,
not a model seed, individual goal, OOD reorder, or policy sampling replicate.
"""
import hashlib
from pathlib import Path
import numpy as np
from common import ROOT
from e41_data import METHODS, SEEDS
from e41_report import verify, D


def audit():
    mean = {}
    for m in METHODS:
        per_seed = []
        for seed in SEEDS:
            raw,stats = verify(seed)
            # In each pair, the left side has less remaining mass in the first history.
            a = raw[m][1,-128:]
            assert np.array_equal(raw['rule'][-128:],np.full(128,2))
            pair = (a[::2] & ~a[1::2]).mean(1)
            success = .5 + (.5129950495049505-.5)*(a[::2].mean()-a[1::2].mean())
            registered = stats[m,'New','OOD','Repeat']
            np.testing.assert_allclose([pair.mean(),success],[registered['paired'],registered['success']])
            per_seed.append(pair)
        mean[m] = np.mean(per_seed,0)
    rng=np.random.default_rng(2026122441)
    idx=rng.integers(64,size=(10000,64))
    lines=['# E41 · Check of repeated OOD pair differences','',
           'A post-hoc exploratory 95% interval. The same left-right pairs were matched per seed, the three seeds\' differences were averaged per pair, and the 64 pairs were then resampled with replacement 10,000 times. It reflects only uncertainty over evaluation pairs at fixed training seeds. It is not used for the main verdict. The unit is %p.',
           '', '|Method|Baseline|Difference|Interval|','|---|---|---:|---:|']
    for m,ref in [('ZFMMean','History'),('ZFMMean','ZGMM4Mean'),('ZFMMean','RawCategoricalMean'),
                  ('ZFMMean','ZFM'),('ZFMMean','ZGaussianMean'),('ZFMMean','ZPoint'),
                  ('RawFMMean','RawPoint'),('RawFMMean','RawGaussianMean'),
                  ('RawFMMean','RawGMM4Mean'),('Posterior','History')]:
        d=100*(mean[m]-mean[ref])
        l,h=np.quantile(d[idx].mean(1),[.025,.975])
        lines.append(f'|{m}|{ref}|{d.mean():+.2f}|[{l:+.2f}, {h:+.2f}]|')
    (D/'audit.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[6:]))


if __name__=='__main__':
    audit()
