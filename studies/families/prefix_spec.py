"""Frozen public-history comparison. No accelerator imports."""
from pathlib import Path
import hashlib
from common import REPO,ROOT,SPLITS,write,note

SPEC=REPO/'research/protocols/20261220_full_prefix.md'
SEEDS=(42,43,44)
# task, worlds per split, K, effective H, short L, evaluation source, z size, actions, threshold
TASKS={
 80:('DarkPoint',256,20,75,128,59,18,2,.2),
 81:('HiddenRoute',256,20,75,75,78,4,2,.6),
 82:('XLand',256,20,243,81,60,64,6,.2),
 83:('Room20',80,40,200,200,56,2,5,80),
 84:('Room10',20,40,100,100,55,2,5,40),
 85:('Room40',320,40,400,400,57,2,5,160),
 86:('Reacher3',256,3,300,300,77,6,2,1),
 87:('Reacher2',64,3,300,300,73,4,2,1),
 88:('MetaFrozenLake',64,10,36,36,72,64,4,.3),
 89:('Push',50,10,500,100,61,2,4,500),
 90:('Alchemy',1536,10,1,10,58,9,6,1.5)}
CONT=(80,81,86,87,89)
ROOM=(83,84,85)
EXTRA=(80,82,*ROOM,89,90)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cases(e):
    return ['Full'] if e==90 else ['Short','Full']
def bases(e):
    return ['DPT','ASTEROID','Point','Gaussian1','FM1']+(['HT','Gaussian8','FM8'] if e in EXTRA else [])
def variants(e,b,c):
    return ['','Hold','Z'] if c=='Full' and b in ('Gaussian1','FM1') else ['']
def methods(e):
    return [b+c+v for b in bases(e) for c in cases(e) for v in variants(e,b,c)]
def raw(e,s,m,sp):
    return ROOT/f'raw/E{e}-{s}-{m}-{sp}.npz'
def modeldir(e,s):
    return ROOT/f'models/E{e}/s{s}'
def out(e):
    return ROOT/f'reports/E{e}'
def check(e):
    assert SPEC.read_bytes()==(out(e)/'registered.md').read_bytes()
    for d in (ROOT,ROOT.parent,REPO,ROOT.parent/'transfer_interventions_1217'):
        if any((d/f).exists() for f in ('PAUSE','STOP')):raise SystemExit(8)
def eval_seed(e):return 2026122400+TASKS[e][5]
