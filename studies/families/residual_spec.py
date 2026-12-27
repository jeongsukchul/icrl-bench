from context_spec import ROOT, REPO, TASK, HEADS, ES, SEEDS, SOURCES, SPLITS, digest, modeldir, raw, out, write, note, name
from decoder_spec import guard as original_guard
PLAN=REPO/'research/protocols/20261220_memory_residual.md'
def check(i):
    original_guard()
    assert digest(PLAN)==digest(out(i)/'registered.md')
PROBES=('Coord','Var','JointC')
NEW=('NoAction','PlusAct')
ALL=('Coord','Event',*NEW,'JointC')
def dest(i,e,s,m,sp):
    return raw(i,s,TASK[e]+m,sp)
