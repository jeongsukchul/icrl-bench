"""DarkPoint geometry / event score factorial design, with E159 controls."""
from itertools import product
import json
import numpy as np
from prefix_spec import ROOT, REPO, SEEDS, SPLITS, write, note, out, raw, digest, modeldir
from partial_spec import check,DIRECT
from aggregation_spec import save,read

ID=160
D=out(ID)
PLAN=REPO/'research/protocols/20261221_valid_score.md'
ES=2026123159
ESTIMATORS=('FM','Gaussian')
NS=(4,64)
SUPPORT=('Raw','Valid')
RULES=('AllMax','NLL','Robust')
BLOCKS=tuple(product(ESTIMATORS,NS))
CELLS=tuple(product(ESTIMATORS,NS,SUPPORT,RULES))
REFS=tuple((m,n,'','') for m,n in product(('Uniform','TrainPrior','GMM4'),NS))+tuple((m,0,'','') for m in DIRECT)
def guard():
    check(138)
    assert digest(PLAN)==digest(D/'registered.md')
def label(m,n,support='',rule=''):
    return m+(f'N{n}' if n else '')+support+rule
def path(s,cell,sp):
    return raw(ID if cell[2] else 159,s,label(*cell),sp)
def previous(s,m,n,sp):
    f=raw(159,s,label(m,n),sp)
    assert digest(f)==json.loads((out(159)/'check.json').read_text())['sha256'][f.name]
    return read(f)
def choices(z,scores,valid):
    # (...,N,18), (...,N,3,2). Goal takes priority on cross-block conflicts.
    v=scores.copy()
    v[...,0,:]=np.maximum(v[...,0,:],.5)
    goal=v[...,0].argmin(-2)
    g=np.take_along_axis(z[...,:2],goal[...,None],axis=-2)
    dist=((g[...,None,None,:]-z[...,None,:,2:].reshape(*z.shape[:-2],1,z.shape[-2],8,2))**2).sum(-1)
    allow=(dist>=((.485/1.5)**2)).all(-1)
    c=v[...,1].swapaxes(-2,-1)
    hazard=np.where(allow if valid else True,c,np.inf).argmin(-1)
    h=np.take_along_axis(z[...,2:],hazard[...,None],axis=-2)
    return np.concatenate((g,h),axis=-1),np.stack((goal,hazard),axis=-1),allow.mean(-1)
