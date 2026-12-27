"""E157 AllMax candidate-count sweep. E156 weights and paired evaluation maps."""
import json
import numpy as np
from allmax_spec import (SEEDS, DIRECT, SPLITS, ROOT, REPO, out, raw, digest, read,
                         save, modeldir, note, guard as old_guard, EVAL, SOURCES,
                         static_draws, PLAN as OLD_PLAN)

ID = 157
PLAN = REPO/'research/protocols/20261220_allmax_budget.md'
COUNTS = (1,2,4,8,16,32,64)
SMALL = (2,4,8)
CELLS = [(m,n) for m in SOURCES for n in COUNTS]+[(m,0) for m in DIRECT]
REPLAY = ROOT/'checks/E157-replay.txt'


def guard():
    old_guard()
    assert digest(PLAN)==digest(out(ID)/'registered.md')


def name(m,n):
    return m+f'N{n}' if n else m


def file(s,m,n,sp):
    return raw(156,s,m,sp) if n in (0,32) else raw(ID,s,name(m,n),sp)


def priors(bank,s,sid):
    left=static_draws(bank,s,sid)
    right=static_draws(bank,s+10000,sid)
    return {k:np.concatenate([left[k],right[k]],axis=2) for k in left}


def check_choice(a,e,y,n):
    assert a.shape==e.shape==(256,20,n,2)
    assert np.isin(a[...,0],[0,1,2]).all() and (np.abs(a[...,1])<=1).all()
    assert np.all((0<=e)&(e<=1)) and not e[:,0].any()
    ix=np.maximum(e,.5).argmin(2)
    np.testing.assert_array_equal(y,np.take_along_axis(a,ix[:,:,None],axis=2)[:,:,0])
    return ix
