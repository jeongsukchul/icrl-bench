"""E91 generalization, reusing the registered Full-history evaluation worlds."""
from prefix_spec import (ROOT, REPO, SEEDS, SPLITS, TASKS, CONT, ROOM, digest,
                         check, modeldir, raw, out, eval_seed, note, write)

SOURCE = dict(enumerate([80,81,82,83,84,85,86,87,88,90],92))
SPEC = REPO/'research/protocols/20261220_transfer_control.md'
CHECKS = SPEC.with_name('20261220_transfer_control_checks.md')
OLD = ('DPTFull','ASTEROIDFull','PointFull','Gaussian1Full','FM1Full')
EST = ('Point','Gaussian','FM')
NEW = tuple(c+m for c in ('BC','Adapt') for m in EST)
def methods(i):
    return OLD+('FMStudent','TruthStudent','TruthBC','TruthAdapt')+NEW+(('Expert',) if i in (92,94) else ())

def path(i,s,m,sp):
    if m in OLD or (i==101 and m=='FMStudent'):
        return raw(SOURCE[i],s,'FM1Full' if m=='FMStudent' else m,sp)
    return raw(i,s,m,sp)

def guard(i):
    check(SOURCE[i])
    assert digest(SPEC)==digest(out(i)/'registered.md')
    assert digest(CHECKS)==digest(out(i)/'checks.md')
