"""Shared locations. No changes to earlier runs."""
import hashlib, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
A = REPO/'runs/track_a_1215'
ROOT = A/'latent_value_1218'
I = A/'transfer_interventions_1217'
D = REPO/'studies/safe_icrl/darkpoint'
S = REPO/'studies/switch_value'
SPLITS = ('ID','OOD')
SEEDS = {'E09':range(42,47),'E17':range(42,45),'E10':range(42,45),'E18':range(42,47)}
ES = dict(E09=2026121911,E17=2026122117,E10=2026122210,E18=2026122218)
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):
    return json.loads(Path(f).read_text())
def raw(exp,seed,sp,tag=''):
    return ROOT/'raw'/f'{exp}{tag}-{seed}-{sp}.npz'
def save(f,**kw):
    tmp=f.with_suffix('.part.npz')
    np.savez_compressed(tmp,**kw)
    tmp.replace(f)
