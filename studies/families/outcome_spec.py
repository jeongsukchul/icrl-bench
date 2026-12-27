"""Registered A-H, M and J comparisons for E130 and E131."""
from prefix_spec import ROOT, REPO, SEEDS, SPLITS, digest, modeldir, raw, out, write, note

PLAN = REPO / 'research/protocols/20261220_code_outcomes.md'
TASK = {130: 'HiddenRoute', 131: 'DarkPoint'}
ENV = {130:81, 131:80}
HEADS = ('FM','Gaussian','GMM4')
DIRECT = ('DPTFull','ASTEROIDFull')
ARMS = ('Base','First','M','C','D','E','F','G','J','H')
METHODS = (*DIRECT,'BasePoint','FirstPoint',*(a+h for h in HEADS for a in ARMS))
TEST = {130:2026123130,131:2026123131}
def fitted(i):
    return ('M','C','D','E','F') + (('H',) if i==131 else ())
def check(i):
    assert digest(PLAN)==digest(out(i)/'registered.md')
    for f in (ROOT,ROOT.parent,REPO,ROOT.parent/'transfer_interventions_1217'):
        if any((f/name).exists() for name in ('PAUSE','STOP')):
            raise SystemExit(8)
