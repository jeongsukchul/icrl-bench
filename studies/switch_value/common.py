"""Paired single-decision study. Do not use test outcomes to fit or tune selectors."""
from pathlib import Path
import hashlib
import json
import numpy as np

REPO = Path(__file__).resolve().parents[2]
EXPERIMENTS = Path(__file__).resolve().parent
ROOT = REPO/'runs/track_a_1215/switch_value_1217'
SC = {'E13':('DarkPoint',20,75,256,2026122113),
      'E14':('XLand',20,243,256,2026122114),
      'E15':('Alchemy',10,2,1536,2026122115)}
SEEDS = (42,43,44)
SPLITS = ('dev','ID','OOD')
METHODS = ('stay','always','half','high','recent','last25','random25','fail25','risk25','value25')
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(exp,seed,split,r,l,provenance,**arrays):
    _,k,h,n,es = SC[exp]
    r,l = np.asarray(r,dtype=float), np.asarray(l)
    assert seed in SEEDS and split in SPLITS and r.shape==l.shape==(2,n,k)
    assert np.isfinite(r).all() and np.all((l>=1)&(l<=h))
    for item in [r,l] + ([arrays['cost']] if exp=='E13' else []):
        np.testing.assert_array_equal(item[0,:,:5], item[1,:,:5])
    file = ROOT/'raw'/f'{exp}-{seed}-{split}.npz'
    assert not file.exists()
    tmp = file.with_suffix('.part.npz')
    np.savez_compressed(tmp,r=r,length=l,seed=seed,split=split,exp=exp,
                        eval_seed=es-100 if split=='dev' else es,
                        provenance=json.dumps(provenance,sort_keys=True),**arrays)
    tmp.replace(file)
    print('verified prefix',file.name,'r shape',r.shape,flush=True)
SC['E16']=('Alchemy',10,2,1536,2026122116)
INFO_METHODS=('stay','always','random25','reward25','info25')
