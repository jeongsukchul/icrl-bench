"""E124 context representation and objective ablations."""
from prefix_spec import REPO, ROOT, SEEDS, SPLITS, modeldir, raw, out, digest, write, note
from reward_transfer import SOURCES
import itertools

E=124
PLAN=REPO/'research/protocols/20261220_context_sweep.md'
ES=2026123124
TASK={81:'HiddenRoute',80:'DarkPoint'}
DIMS={81:dict(Full=4,Goal=1,Scalar=2,Gain=5,Teacher=8),80:dict(Full=18,Goal=2,Two=6,Four=10,Teacher=32)}
HEADS=('Gaussian','GMM4','FM')
ABL=('Mixed','Beta05','Beta10','MSE')
def arms(e):
    return list(itertools.product(DIMS[e],HEADS))+[('Full',h) for h in ABL]
def name(e,v,h):return TASK[e]+v+h
def file(e,s,v,h,step=2000):
    reuse=v=='Full' and h in HEADS
    path=modeldir(123 if reuse else E,s)
    return path/((TASK[e]+h if reuse else name(e,v,h))+('' if step==2000 else str(step))+'.msgpack')
def guard():
    assert digest(PLAN)==digest(out(E)/'registered.md')
    for folder in (ROOT,ROOT.parent,REPO,ROOT.parent/'transfer_interventions_1217'):
        if any((folder/f).exists() for f in ('STOP','PAUSE')): raise SystemExit(8)
