"""E161. One fresh paired split, three scoring rules for every valid proposal source."""
from itertools import product
import json
import numpy as np
from valid_spec import (ROOT, REPO, SEEDS, SPLITS, write, note, out, raw, digest,
                        modeldir, check, DIRECT, save, read, choices, label, previous)
ID=161
ES=2026123161
D=out(ID)
PLAN=REPO/'research/protocols/20261221_score_replication.md'
ESTIMATORS=('FM','Gaussian','GMM4','Uniform','TrainPrior')
RULES=('AllMax','NLL','MinMax')
NS=(4,64)
BLOCKS=tuple(product(ESTIMATORS,NS))
CELLS=tuple((m,n,'Valid',r) for m,n in BLOCKS for r in RULES)
REFS=tuple((m,0,'','') for m in DIRECT)
WORK=((('FM',64),('Gaussian',4),('Uniform',4)),
      (('Gaussian',64),('GMM4',4),('TrainPrior',4)),
      (('GMM4',64),('FM',4),('DPTFull',0)),
      (('Uniform',64),('TrainPrior',64),('ASTEROIDFull',0)))
assert sorted(sum(WORK,()))==sorted(BLOCKS+tuple((m,0) for m in DIRECT))

def path(s,cell,sp):
    return raw(ID,s,label(*cell),sp)

def guard():
    check(138)
    assert digest(PLAN)==digest(D/'registered.md')
    assert digest(out(159)/'registered.md')==digest(REPO/'research/protocols/20261220_count_dark.md')
