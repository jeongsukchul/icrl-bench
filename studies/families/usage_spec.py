"""Frozen comparisons following E115."""
from prefix_spec import REPO, ROOT, out, raw, digest, write, SEEDS, SPLITS, modeldir, note
import json
PLAN=REPO/'research/protocols/20261220_usage.md'
OLD=('DPTFull','ASTEROIDFull','PointFull','Gaussian1Full','FM1Full')
KINDS=('FM','Gaussian','Point')
NEW={116:tuple(a+b for b in KINDS[:2] for a in ('Raw','Project','Swap','Both'))+('RandomGate',),
     117:tuple(a+b for b in KINDS for a in ('Current','Shift','All'))+('Zero',)}
REFERENCES={116:('AdaptPoint','AdaptGaussian','AdaptFM','TruthAdapt'),117:('TrainTruth','TrainCurrent')}
SET={116:('HiddenRoute',20,75,2026122478,'RawGaussian'),117:('Reacher10',3,300,2026122513,'ShiftFM')}
def methods(e):
    return OLD+REFERENCES[e]+NEW[e]
def src(e,m):
    if m in NEW[e]:return e
    if m in OLD:return 81 if e==116 else 113
    assert m in REFERENCES[e]
    return 93 if e==116 else 114
def guard(e):
    assert digest(PLAN)==digest(out(e)/'registered.md')
    assert digest(PLAN.with_name("20261220_usage_checks.md"))==digest(out(e)/"extra.md")
    for d in (ROOT,ROOT.parent,REPO,ROOT.parent/'transfer_interventions_1217'):
        if any((d/f).exists() for f in ('PAUSE','STOP')):raise SystemExit(8)
def ref(e,s,m,sp):
    import numpy as np
    parent=src(e,m)
    p=raw(parent,s,m,sp)
    assert parent!=e and digest(p)==json.loads((out(parent)/'check.json').read_text())['sha256'][p.name]
    with np.load(p) as a:return dict(a)
