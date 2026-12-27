"""Fixed inputs for two independent held-out DarkPoint experiments."""
import hashlib, json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
A=REPO/'runs/track_a_1215'
BASE=A/'latent_value_1218'
INTER=A/'transfer_interventions_1217'
ROOT=A/'latent_next'
LEGACY=REPO/'studies/latent_value'
D=REPO/'studies/safe_icrl/darkpoint'
PLAN=REPO/'research/protocols/20261218_latent_run.md'
PROTOCOL=REPO/'research/protocols/20261218_latent_next.md'
SEEDS={'E19':range(42,45),'E20':range(42,47)}
EVAL={'E19':2026122319,'E20':2026122320}
STREAM={'E19':{'ID':[101],'OOD':[102]}, 'E20':{'ID':[201,203],'OOD':[202,204]}}
SPLITS=('ID','OOD')
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def store(p,data):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def read(p):
    return json.loads(p.read_text())
def output(exp,s,split,part):
    return ROOT/'raw'/f'{exp}-{s}-{split}-{part}.npz'
def save(path,**arr):
    tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,**arr)
    tmp.replace(path)
def worlds(exp,stream):
    p=ROOT/'checks'/f'{exp}-worlds-{stream}.npz'
    assert read(ROOT/'checks/worlds.json')['files'][p.name]==sha(p)
    with np.load(p) as w:
        return tuple(w[k] for k in ('layouts','budgets','seeds'))
