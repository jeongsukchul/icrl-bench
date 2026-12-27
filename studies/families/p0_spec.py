from partial_spec import (REPO, SEEDS, SPLITS, HEADS, DIRECT, check, modeldir, raw, out, digest, write, note)
from partial_spec import PLAN as LEARN

PLAN=REPO/'research/protocols/20261220_p0_evidence.md'
ES=2026123147
MASKS=('Full','Empty','Drop','Match')
DECISIONS=('Uniform','HitLock','FrozenPoint','FrozenSample','UpdatedPoint','UpdatedSample')
REPAIRS=('Original','Gate','Goal','Both','Random','Range')
REFS=(*DIRECT,'HitLock','UpdatedSample')
METHODS={145:tuple(a+h for h in HEADS for a in MASKS),146:(*DECISIONS,*DIRECT),
         147:(*REFS,*(a+h for h in HEADS for a in REPAIRS))}
def guard(i):
    check(137)
    assert digest(PLAN)==digest(out(i)/'registered.md')
def file(i,s,m,sp):
    return raw(146 if i==147 and m in REFS else i,s,m,sp)

# Keep internal arm IDs fixed for the exact same intervention and seed schedules.
import os
REPEAT = os.environ.get("ICRL_P0_REPLICATION") == "1"
def report_id(i):
    return i+3 if REPEAT and i in METHODS else i

if REPEAT:
    from partial_spec import out as _out
    SEEDS = tuple(range(45,51))
    PLAN = PLAN.with_name('20261220_p0_seeds.md')
    def out(i):
        return _out(report_id(i))
    def file(i,s,m,sp):
        assert s in SEEDS
        return raw(report_id(146 if i==147 and m in REFS else i),s,m,sp)
