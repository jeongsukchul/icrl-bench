import numpy as np
from common import REPO,ROOT,SPLITS
from reuse_spec import SEEDS,sha
E='E54'
ES=2026122454
K=40
CASES={'Easy':(10,100,20),'Hard':(20,200,80)}
MODES=('Base','Hold','Random','Z','Replay','Memory')
ARMS=tuple(a+b for a in ('FM','Gaussian') for b in MODES)+('Point','PointMemory','UniformMemory','Oracle')
REF=ROOT.parent/'navigation_1217/reference/asteroid'
PROTOCOL=REPO/'research/protocols/20261219_e54_darkroom.md'
OUT=ROOT/'reports/E54'
def grids(dim):
    g=np.indices((dim,dim)).reshape(2,-1).T
    np.random.RandomState(0).shuffle(g)
    return np.split(g,[4*len(g)//5])
def path(s,sp,case):return ROOT/f'raw/E54-{s}-{sp}-{case}.npz'
def model(s,case):return ROOT/f'models/E54/{case}-{s}.pt'
def hashes(s,case):
    p=REPO/'studies/families'
    return [sha(v) for v in (model(s,case),PROTOCOL,p/'e54_specs.py',p/'e54_eval.py',
            REF/'environments/darkroom_env.py',REF/'environments/create_envs.py',REF/f'configs/darkroom-{case.lower()}.yaml')]
