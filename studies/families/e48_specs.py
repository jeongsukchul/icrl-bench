"""Frozen E48 arm labels and evaluation random tapes."""
from pathlib import Path
BASE=Path(__file__).resolve().parents[2]/'runs/track_a_1215'
B=BASE/'families_1218'
SAVE=B/'models/E48'
EVAL=tuple(range(2026124801,2026124806))
SEEDS=(42,43,44)
GROUPS={'A':('Teacher','Exact','FM','Exp','InvSqrt','FMRepeat'),
        'B':('Count','Switch','Recode','Learned','Residual','Zero')}
MODES=GROUPS['A']+GROUPS['B']
N=320
TAPE=2026124847
def raw(g,s):return B/f'raw/E48-{g}-{s}.npz'
def fitted(s):return SAVE/f'fit-{s}.npz'
def frozen(s):return B/f'models/E47/Original-{s}.npz'
