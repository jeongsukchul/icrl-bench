"""Regenerate E124 only to read the already-observed hit location; assert exact hashes via dataset()."""
from vae_probe import dataset
from residual_spec import *
import numpy as np
for s in SEEDS:
    check(127)
    for (sp,src),(seq,info) in dataset(81,s).items():
        ix=info['index']
        xy=seq[np.arange(len(ix)),info['lengths'][:,0],-5:-3]
        write(out(127)/f'{s}_{sp}_{src}.npz',xy=xy,index=ix,goal=info['goal'],prefix_hash=info['prefix_hash'])
