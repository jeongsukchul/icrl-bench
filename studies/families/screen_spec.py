"""Registered episode-level reuse screen."""
import hashlib
import numpy as np
from common import ROOT,REPO,SPLITS

SPEC=REPO/'research/protocols/20261220_transfer_screen.md'
SEEDS=(42,43,44)
TASKS={71:('XLand',256,20,243),72:('MetaFrozenLake',64,10,36),73:('Reacher2',64,3,300),
       74:('Reacher3',64,3,300),75:('HiddenRoute',64,20,75)}
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def out(e): return ROOT/f'reports/E{e}'
def path(e,s,m,sp):return ROOT/f'raw/E{e}-{s}-{m}-{sp}.npz'
def es(e):return 2026122400+e
def check(e):
    assert sha(SPEC)==sha(out(e)/'registered.md')
    for root in (REPO,ROOT,ROOT.parent):
        if any((root/x).exists() for x in ('STOP','PAUSE')):raise SystemExit(8)

def peaks(x,bw=.35):
    """Per-query standardized scalar projection. Require a valley at least 20% deep."""
    sd=x.std(-1,keepdims=True)
    x=(x-x.mean(-1,keepdims=True))/np.maximum(sd,1e-6)
    u=np.linspace(-3,3,61,dtype='f')
    den=np.exp(-.5*((x[...,None]-u)/bw)**2).mean(-2)
    lo=np.maximum.accumulate(den,axis=-1)
    hi=np.maximum.accumulate(den[...,::-1],axis=-1)[...,::-1]
    weak=np.minimum(lo,hi)
    return ((den<.8*weak)&(weak>.25*den.max(-1,keepdims=True))).any(-1)&(sd[...,0]>1e-5)

def diag(z,act,ref):
    # Last dimensions are sample and feature. RMS comparisons use identical draws.
    def en(v):return 2*v.var(-2,ddof=1).sum(-1)
    def disagree(v):
        label=v.argmax(-1)
        return (label[...,::2]!=label[...,1::2]).mean(-1)
    return dict(zenergy=en(z),aenergy=en(act),teacherenergy=en(ref),diff=disagree(act),
                refdiff=disagree(ref),projection=z[...,0],aprojection=act[...,0])

arms=('Frozen','Offline','Relation','OnPolicy','Both')
models=('fm','gaussian')
def methods(e):
    if e==71:return [a+t for a in models for t in ('Base','True','Swap','Clear')]
    return ['True','Point','Direct']+[a+t+m for a in models for t in arms for m in ('Base','Hold')]
