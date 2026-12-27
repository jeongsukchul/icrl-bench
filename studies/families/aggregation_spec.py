"""Registered HiddenRoute evidence aggregation comparisons."""
from matched_spec import (ROOT,REPO,SEEDS,HEADS,DIRECT,SPLITS,N,histories,allocate,
                          out,check,digest,raw,modeldir,write,note,json,np)
PLAN=REPO/'research/protocols/20261220_aggregation.md'
SCORES=('Max','Likelihood','Learned')
FORK=('Base','Max','MaxShuffle','Likelihood','LikelihoodShuffle','Learned','LearnedShuffle')
RUN=('Base','Max','Likelihood','Learned','Write')
ALL=tuple('All'+m for m in SCORES)
ES={154:2026123152,155:2026123155}
def guard(i):
    check(137)
    assert i in ES and digest(out(i)/'registered.md')==digest(PLAN)
def methods(i):
    return [*DIRECT,*(ALL if i==155 else ()),*(m+h for h in HEADS for m in (FORK if i==154 else RUN))]
def original(s,sp):
    p=raw(153,s,'Fork',sp)
    assert digest(p)==json.loads((out(153)/'check.json').read_text())['sha256'][p.name]
    with np.load(p) as f:return dict(f)
def save(path,**data):
    write(path,**data)
    path.with_suffix('.sha').write_text(digest(path))
def read(path):
    assert digest(path)==path.with_suffix('.sha').read_text()
    with np.load(path) as f:return dict(f)
