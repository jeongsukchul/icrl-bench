"""Paired exposure correction. Links are immutable references to the previous study."""
import json
from prefix_spec import REPO, ROOT, SEEDS, SPLITS, TASKS, CONT, digest, check, out, modeldir, raw, eval_seed, note, write
from control_spec import SOURCE, OLD, EST, NEW as BASE
PARENTS={**{s+10:s for s in SOURCE},112:91}
ENV={i:SOURCE.get(parent,89) for i,parent in PARENTS.items()}
REUSE=OLD+('FMStudent',)+BASE
BRANCHES=('Est','Visit')
NEW=tuple(b+k for k in ('FM','Gaussian','Point') for b in BRANCHES)
METHODS=REUSE+NEW
SPEC=REPO/'research/protocols/20261220_estimated_feedback.md'


def path(i,s,m,sp):
    src=i
    if m in REUSE:
        src=ENV[i] if m in OLD else PARENTS[i]
        if i==111 and m=='FMStudent':
            src,m=90,'FM1Full'
    return raw(src,s,m,sp)


def guard(i):
    check(ENV[i])
    assert digest(out(i)/'registered.md')==digest(SPEC)
    assert (ROOT/f'reports/E{PARENTS[i]}.md').exists()


def trainfile(i,s,m):
    return modeldir(i,s)/(m+'.json')


def done(i,s):
    return all(path(i,s,m,sp).exists() for sp in SPLITS for m in NEW)
