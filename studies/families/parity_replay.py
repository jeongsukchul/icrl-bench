"""Additional validation after launch. Replay the first evaluation world of each arm natively."""
import time
import numpy as np
from parity_spec import raw,methods,out,splits,SEEDS,write,digest
from official_bank import native,al
i=177
steps=0
for sp in splits(i):
    with np.load(out(i)/(sp+'.npz')) as f:
        level=str(f['level']);seed=int(f['source'][0])
    for s in SEEDS:
        for m in methods(i):
            p=raw(i,s,m,sp)
            while not p.exists():time.sleep(5)
            env=native(level,seed)
            env.reset()
            with np.load(p) as data:
                assert data['source'][0]==seed
                for t,(a,r) in enumerate(zip(data['action'][0].ravel(),data['step_reward'][0].ravel())):
                    result=env.step(int(a))
                    assert result.reward==r and result.last()==(t==199)
                    steps+=1
            print(sp,s,m,steps,flush=True)
assert steps==9600
from pathlib import Path
write(out(i)/'native-replay.json',steps=steps,symbolic_alchemy_sha256=digest(Path(al.__file__)),world_index=0)
