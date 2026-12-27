"""Across-task tests of retaining a successful control input."""
from common import ROOT,REPO,SPLITS
import hashlib
SEEDS=(42,43,44)
ES={'E51':2026122451, 'E52':2026122452}
DIM={'E51':(50,10,500),'E52':(1536,10,2)}
TITLE={'E51':'Push reuse', 'E52':'Alchemy reuse'}
MODES=('Base','Hold','Random','Z','Replay')
FAMILIES=('FM','Gaussian','Point')
def labels(family):
    return (family,) if family=='Point' else tuple(family+m for m in MODES)
METHODS=tuple(m for a in FAMILIES for m in labels(a))
CONDITIONS={'E51':('Jitter','Fixed'),'E52':('Axis',)}
def raw(e,s,sp,case):return ROOT/f'raw/{e}-{s}-{sp}-{case}.npz'
def out(e):return ROOT/f'reports/{e}'
def protocol(e):return REPO/f'research/protocols/20261219_{e.lower()}_reuse.md'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def models(e,s):
    if e=='E51':
        return [ROOT/f'models/E28/net-{a}-{s}.npz' for a in ('fm','gaussian')]
    folder=ROOT.parent/f'alchemy_e11_1217/out/{s}'
    return [folder/'ppo200.msgpack',folder/'est.msgpack',ROOT.parent/'alchemy_p9_1216/control.npz']
def sources(e):
    names=['reuse_spec.py',e.lower()+'_eval.py']
    if e=='E51':names+=['mw_fit.py']
    return [REPO/'studies/families'/k for k in names]
def hashes(e,s):return [sha(f) for f in models(e,s)+sources(e)+[protocol(e)]]
