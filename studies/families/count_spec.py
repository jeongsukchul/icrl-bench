"""Independent evaluation worlds and nested proposals for E158/E159."""
import os
import numpy as np
from allmax_spec import (DIRECT, SPLITS, ROOT, REPO, out, raw, digest, read, save, modeldir,
                         note, SOURCES, check)
from budget_spec import COUNTS, SMALL, CELLS, name, priors as route_priors, check_choice as route_choice

ID=int(os.environ['COUNT_ID'])
assert ID in (158,159)
DARK=ID==159
EVAL=2026123000+ID
ENV='DarkPoint' if DARK else 'HiddenRoute'
SEEDS=tuple(range(42,45 if DARK else 51))
PLAN=REPO/'research/protocols'/('20261220_count_dark.md' if DARK else '20261220_count_replication.md')
SCENE=('world','keys','budget') if DARK else ('world','starts')

def guard():
    check(138 if DARK else 137)
    assert digest(PLAN)==digest(out(ID)/'registered.md')

def file(s,m,n,sp):
    return raw(ID,s,name(m,n),sp)

def priors(bank,s,sid):
    if not DARK:return route_priors(bank,s+50000,sid)
    from count_dark_data import static
    return static(bank,s,sid)

def check_choice(a,e,y,n):
    if not DARK:return route_choice(a,e,y,n)
    assert a.shape==(256,20,n,18) and e.shape==(256,20,n,2)
    assert (np.abs(a)<=1).all() and np.all((0<=e)&(e<=1)) and not e[:,0].any()
    ix=np.maximum(e,.5).argmin(2)
    idx=ix[:,:,:,None].repeat([2,16],axis=2).reshape(256,20,1,18)
    np.testing.assert_array_equal(y,np.take_along_axis(a,idx,axis=2)[:,:,0])
    return ix
