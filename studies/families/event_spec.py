"""Frozen definitions for the two non-navigation tests."""
from itertools import product
from partial_spec import (SEEDS, SPLITS, TASKS, REPO, ROOT, raw, modeldir, out, write,
                          note, digest, DIRECT, check as source_check, PLAN as OLD)
PLAN=REPO/'research/protocols/20261221_event_transfer.md'
ENV={162:90,163:82}
SRC={162:136,163:140}
ES={162:2026123162,163:2026123163}
SOURCES=('Uniform','TrainPrior','Gaussian','GMM4','FM')
RULES=('AllMax','MinMax','MaxNLL','SumNLL')
NS=(4,64)
CELLS=tuple(product(SOURCES,NS,RULES))
def label(m,n,r):return f'{m}N{n}{r}'
METHODS=tuple(label(*cell) for cell in CELLS)+DIRECT
def guard(i):
    source_check(SRC[i])
    assert digest(PLAN)==digest(out(i)/'registered.md')
def persist(i,s,m,sp,**a):
    path=raw(i,s,m,sp)
    assert not path.exists()
    write(path,method=m,seed=s,split=sp,eval_seed=ES[i],protocol=digest(PLAN),**a)
    path.with_suffix('.sha').write_text(digest(path))
