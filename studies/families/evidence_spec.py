"""Shared specifications for public-memory content and access studies."""
from partial_spec import (ROOT, REPO, DIRECT, HEADS, TASKS, SEEDS, SPLITS, CONT,
                          ENV, CTRL, SOURCE, DELTA, out, digest, raw, modeldir, note, write)
from partial_spec import check as base_check
PLAN = REPO/'research/protocols/20261221_evidence_access.md'
BASE = {165:137,166:138,167:136,168:139}
MEM = ('DPTMemory','ASTEROIDMemory')
MODES = ('Free','Write','Swap','Prior','PriorSwap')
def p0(i):return i if i in BASE else i-4
def source(i):return BASE[p0(i)]
def env(i):return ENV[source(i)]
def test(i):return 2026123200+i
def methods(i):
    if i in BASE:return [*DIRECT,*(a+h for h in HEADS for a in MODES)]
    return [*DIRECT,*MEM,'WritePoint','PointNoise','WriteGaussian','WriteGMM4','WriteFM']
def result(i,s,m,sp):
    return raw(i,s,m,sp)
def check(i):
    base_check(source(i))
    assert digest(PLAN)==digest(out(i)/'registered.md')
