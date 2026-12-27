from prefix_spec import (ROOT,REPO,SEEDS,SPLITS,TASKS,ROOM,CONT,raw,modeldir,
                         write,note,out,digest,eval_seed)
from outcome_spec import DIRECT,HEADS
PLAN=REPO/'research/protocols/20261220_outcome_transfer.md'
ENV={132:90,133:84,134:82,135:86}
CTRL={132:101,133:96,134:94,135:98}
DELTA={132:1.5,133:40,134:.2,135:1}
ARMS=('Base','First','M','C','D','E','F','G','J','H','P')
def arms(i):return [a for a in ARMS if i!=132 or a not in ('F','J')]
def fits(i):return [a for a in arms(i) if a in ('M','C','D','E','F','P')]
def methods(i):return [*DIRECT,'BasePoint','FirstPoint',*(a+h for h in HEADS for a in arms(i))]
def result(i,s,m,sp):return raw(ENV[i] if m in DIRECT else i,s,m,sp)
def check(i):
    assert digest(PLAN)==digest(out(i)/'registered.md')
    for d in (ROOT,ROOT.parent,REPO,ROOT.parent/'transfer_interventions_1217'):
        if any((d/name).exists() for name in ('PAUSE','STOP')):raise SystemExit(8)
