"""Descriptive only. Count previously seen goal events at the 640 training queries."""
import hashlib
import numpy as np
from lake_replay import source, read
from parity_spec import *

def run():
    from prefix_run import archive
    from parity_world import make
    lines=['# E210 · Cases that saw a success at least once before the training query','',
           'Post-hoc descriptive statistics. Counts whether a goal reach occurred in the valid transitions before the time point of the 640 labels. '
           'The outcome of the current correct action and later transitions were excluded. The E190 fixed data were reconstructed from the generation seed and checked against transition counts and batch assignment. '
           'These numbers do not indicate evaluation scores or causal effects.','','|Seed|E190 random actions|E210 ASTEROID|','|---|---:|---:|']
    for s in SEEDS:
        ref=source(s)
        g=make(190,s)
        x,q,y,_,_,end=archive(g)
        original=read(modeldir(190,s)/'Point.coverage')
        assert int(end.sum())==original['available']
        before=after=steps=0
        signature=hashlib.sha256()
        for stage in range(10):
            rng=np.random.default_rng([s,177,stage])
            ids=rng.permutation(g.ntrain)[:64]
            f=rng.random(64)
            episodes=np.rint(q[ids,:,2]*10).astype(int)
            valid=(np.arange(x.shape[1])[None,:]<end[ids,None])&(episodes==stage)
            t=valid.argmax(1)+(f*valid.sum(1)).astype(int)
            def past(tokens,t):
                mask=np.arange(tokens.shape[1])[None,:]<t[:,None]
                assert np.all((tokens[:,:,-2]*mask).sum(1)==stage)
                return int(((tokens[:,:,-1]*mask).sum(1)>0).sum())
            before+=past(x[ids],t)
            with np.load(modeldir(210,s)/f'stage{stage}.npz') as ar:
                after+=past(ar['0'],ar['4'])
                steps+=int(ar['0'][:,:,4:8].sum())
            idx=np.r_[rng.permutation(64)+stage*64,rng.integers(64*(stage+1),size=64*399)]
            rng.shuffle(idx)
            signature.update(ids.tobytes()+idx.tobytes())
        assert signature.hexdigest()==original['assignment']==ref['assignment']
        assert steps==ref['available']
        lines.append(f'|{s}|{before}/640|{after}/640|')
    print(*lines,sep='\n')
    (out(210)/'coverage.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':run()
