from common import REPO,ROOT,SPLITS
from reuse_spec import sha, SEEDS
E='E53'
ES=2026122453
N,K,H=256,20,243
CASES=('Fresh','Fixed')
ARMS={a:tuple(name+b for b in ('Base','Hold','Random','Z','Replay')) for a,name in [('fm','FM'),('gaussian','Gaussian')]}
ARMS.update(det=('Point','PointZ'),direct=('Direct','DirectZ'),direct_ip=('DirectIP',),gmm=('GMM4',))
PROTOCOL=REPO/'research/protocols/20261219_e53_xland.md'
OUT=ROOT/'reports/E53'
SRC=REPO/'runs/xland_z64'
def model(s,a):return REPO/f'runs/xland_joint/{a}/{s}/model.msgpack'
def path(s,a,sp,case):return ROOT/f'raw/E53-{s}-{a}-{sp}-{case}.npz'
def hashes(s,a,sp):
    p=REPO/'studies/families'
    return [sha(f) for f in [model(s,a),SRC/(sp+'.npz'),PROTOCOL,p/'e53_specs.py',p/'e53_eval.py',
              ROOT.parent/'src/icrl_bench/learners/ppo/xland_joint.py',ROOT.parent/'src/icrl_bench/imitation/xland_posterior.py']]
