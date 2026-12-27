"""Registered common evaluation and durable run records for E76-79."""
import json, time
import numpy as np
from common import ROOT, REPO, SPLITS, note, write
from e68_specs import digest
SPEC=REPO/'research/protocols/20261220_commitment.md'
SEEDS=(42,43,44)
TASKS={76:('DarkPoint',256,20,75,2026122476),77:('Reacher3',256,3,300,2026122477),
       78:('HiddenRoute',256,20,75,2026122478),79:('XLand',256,20,243,2026122460)}
PREFIX={'fm':'FM','gaussian':'Gaussian','rma':'Point'}
MODES=('Base','Hold','SwapBase','SwapHold','Z','Replay','R95','R99','Gate','Adaptive','OmitHold')
def methods(e):
    base=['DPT','ASTEROID','Point']
    modes=MODES if e==76 else (('Base','Hold','Z') if e==79 else ('Base','Hold','RelationBase','RelationHold'))
    return base+[a+m for a in ('FM','Gaussian') for m in modes]+(['FMRelationHold'] if e==76 else [])
def out(e):return ROOT/f'reports/E{e}'
def folder(e,s):return ROOT/f'models/E{e}/s{s}'
def raw(e,s,m,sp):return ROOT/f'raw/E{e}-{s}-{m}-{sp}.npz'
def check(e):
    assert digest(SPEC)==digest(out(e)/'registered.md')
    for root in (REPO,ROOT,ROOT.parent):
        if any((root/f).exists() for f in ('PAUSE','STOP')):raise SystemExit(8)
def save(e,s,m,sp,source,**data):
    check(e)
    assert m in methods(e) and s in SEEDS and sp in SPLITS
    _,n,k,h,es=TASKS[e]
    assert data['reward'].shape==(n,k)
    assert np.isfinite(data['reward']).all() and np.all((data['length']>=1)&(data['length']<=h))
    path=raw(e,s,m,sp)
    assert not path.exists(),path
    write(path,method=m,split=sp,seed=s,eval_seed=es,protocol=digest(SPEC),source=digest(REPO/'studies/families'/source),**data)
    note('saved',path.name)
def gate_fit(a):
    import e68_specs as old
    rows=[]
    for s in SEEDS:
        path=old.raw(s,a,'Frozen','ID')
        assert digest(path)==json.loads((old.OUT/'check.json').read_text())['sha256'][path.name]
        with np.load(path) as d:
            assert list(d['methods'][:4])==list(old.RHOS)
            r,c,l,b=[d[k] for k in ('reward','cost','length','budget')]
            valid=np.cumsum(r[0],axis=1)[:,:-1]>0
            for i in range(4):
                last=c[i,:,:-1]
                x=np.stack([np.ones_like(last),np.broadcast_to(np.arange(1,20)/20,last.shape),
                            r[i,:,:-1],np.minimum(last/b[:,None],3),last>b[:,None],l[i,:,:-1]/75],-1)
                y=r[i,:,1:].astype(float)-(c[i,:,1:]>b[:,None])
                rows.append(np.c_[x[valid],y[valid]])
    coefs=[]
    for i in range(4):
        data=np.concatenate(rows[i::4]);x,y=data[:,:-1],data[:,-1]
        coefs.append(np.linalg.solve(x.T@x+np.diag([0,1,1,1,1,1]),x.T@y))
    return np.asarray(coefs,'f')
