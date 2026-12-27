"""Held-out action-variance comparison, frozen E05 models."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRE = HERE.parent / 'latent_next'
sys.path.insert(0, str(PRE))
from config_next import A, BASE, INTER, D, sha, read, save, store, ROOT as OLD
from lineage import validate_replay
ROOT = A / 'action_match'
PLAN = REPO / 'research/protocols/20261218_action_match.md'
REPORT = ROOT / 'reports/E22'
SEEDS = tuple(range(42,47))
SPLITS = ('ID','OOD')
STREAM = {'ID':[221,223], 'OOD':[222,224]}
EVAL = 2026122322
METHODS = ('GG','GateFM','ActionG','HeadG')

def output(seed,sp,stream):
    return ROOT/'raw'/f'E22-{seed}-{sp}-{stream}.npz'

def worlds(st):
    p=ROOT/'checks'/f'E22-worlds-{st}.npz'
    assert read(ROOT/'checks/worlds.json')['files'][p.name]==sha(p)
    with np.load(p) as a:
        return tuple(a[k] for k in ('layouts','budgets','seeds'))

def integrity():
    validate_replay()
    for rel,h in read(ROOT/'checks/inputs.json').items():
        if sha(REPO / rel)!=h:
            raise ValueError('Registered input changed '+str(rel))
    assert read(ROOT/'checks/goal_overlap.json')['overlap']==0
