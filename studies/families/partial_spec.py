"""Public evidence-conditioned estimation, E136-140."""
from prefix_spec import (ROOT, REPO, SEEDS, SPLITS, TASKS, CONT, raw, modeldir,
                         write, note, out, digest, eval_seed)
from outcome_spec import DIRECT, TEST

PLAN=REPO/'research/protocols/20261220_partial_context.md'
SOURCE={136:132,137:130,138:131,139:135,140:134}
ENV={136:90,137:81,138:80,139:86,140:82}
CTRL={136:101,137:93,138:92,139:98,140:94}
DELTA={136:1.5,137:.5,138:.5,139:1,140:.2}
HEADS=('Point','Gaussian','GMM4','FM')
def arms(i):
    return ('Whole','Input','Cond') if i==140 else ('Free','Write','Input','Cond')
def methods(i):return [*DIRECT,*(a+h for h in HEADS for a in arms(i))]
def test(i):return TEST.get(SOURCE[i],eval_seed(ENV[i]))
def result(i,s,m,sp):
    if m not in DIRECT:return raw(i,s,m,sp)
    return raw(SOURCE[i] if i in (137,138) else ENV[i],s,m,sp)
def check(i):
    assert digest(PLAN)==digest(out(i)/'registered.md')
    for d in (ROOT,ROOT.parent,REPO,ROOT.parent/'transfer_interventions_1217'):
        if any((d/name).exists() for name in ('PAUSE','STOP')):raise SystemExit(8)
