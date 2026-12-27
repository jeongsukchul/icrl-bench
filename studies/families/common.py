from pathlib import Path
import os, json, time
import numpy as np
REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'runs/track_a_1215/families_1218'
SPLITS=('ID','OOD')
def write(path,**data):
    tmp=path.with_name(f'{path.name}.{os.getpid()}.tmp')
    if path.suffix=='.npz':
        with tmp.open('wb') as f:
            np.savez_compressed(f,**data)
    else:
        tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(path)
def note(*args): print(time.strftime('%F %T'),*args,flush=True)
def save(exp,seed,split,methods,reward,**extra):
    assert reward.ndim==3 and len(reward)==len(methods) and np.isfinite(reward).all()
    write(ROOT/'raw'/f'{exp}-{seed}-{split}.npz',methods=np.array(methods),reward=reward,seed=seed,
          split=split,eval_seed=2026122400+int(exp[1:]),**extra)
    note(exp,seed,split,methods,reward.sum(-1).mean(-1).round(3))
