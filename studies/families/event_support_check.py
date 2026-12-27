"""Post-hoc E162 support stratification, conditioned on identical AllMax prefixes."""
import numpy as np
from event_spec import *
with np.load(ROOT.parent/'alchemy_p9_1216/control.npz') as f:t=f['t']
d=out(162)
lines=['# E162 · True-rule selection rate on the same candidates','','Post-hoc descriptive statistics. 42·43·44, 1536 per split. MaxNLL and SumNLL were each applied to the common candidates right before the choice in episodes 2~10 of the AllMax rollouts. When the answer is absent, the number of contradicted histories is measured. Nothing was selected by the answer and no policy was re-run. This is not a causal decomposition of cumulative Return.','','|Split|Candidates|Answer included|Prefixes|Max true selection %|Cumulative true selection %|Max contradictions|Cumulative contradictions|','|---|---|---|---|---|---|---|---|']
for sp,n in product(SPLITS,NS):
 rows=[]
 for s,m in product(SEEDS,SOURCES):
    with np.load(raw(162,s,label(m,n,'AllMax'),sp)) as f:
        w=f['world'][:,None]
        axis,a=f['order'],f['action']
        obs=t[w,axis,a]
        errors=t[np.arange(48),axis[...,None],a[...,None]]!=obs[...,None]
        counts=errors.cumsum(1)-errors
        ids=f['sig'].astype(int)
        chosen=np.take_along_axis(ids,f['ix'][:,:,2:],axis=-1)
        rows.append(np.concatenate(((ids==w[...,None]).any(-1,keepdims=True),chosen==w[...,None],np.take_along_axis(counts,chosen,axis=2)),axis=-1)[:,1:].reshape(-1,5))
 rows=np.vstack(rows)
 for positive in (1,0):
    v=rows[rows[:,0]==positive]
    vals=v.mean(0)[1:]*[100,100,1,1]
    lines.append(f'|{sp}|{n}|{positive}|{len(v)}|'+ '|'.join(f'{z:.4f}' for z in vals)+'|')
print(*lines[-4:],sep='\n')
(d/'support.md').write_text('\n'.join(lines)+'\n')
