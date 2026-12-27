"""Generate new evaluation worlds only. Training banks and teachers remain unchanged."""
from success_spec import *
import numpy as np

def alchemy_bank():
    from official_bank import al,tables,native
    constraints=al.possible_constraints()
    graph=al.graph_distr
    dist=graph(constraints)
    al.possible_constraints=lambda:constraints
    al.graph_distr=lambda cs:dist if cs is constraints else graph(cs)
    seen=set()
    for sp in ('train',*SPLITS):
        with np.load(out(177)/(sp+'.npz')) as f:seen.update(map(bytes,f['world']))
    for j,sp in enumerate(SPLITS):
        level='rotation_and_'+('bottleneck3' if j else 'random_bottleneck')
        rows=[]
        seed=es(209)+500000+100000*j
        while len(rows)<128:
            item=tables(native(level,seed))
            item['source']=np.int64(seed)
            seed+=1
            token=item['world'].tobytes()
            if token in seen:continue
            seen.add(token)
            rows.append(item)
        write(out(209)/(sp+'.npz'),**{k:np.stack([a[k] for a in rows]) for k in rows[0]})
        note(sp,level,len(rows),seed)

def corners_bank():
    from parity_world import make
    g=make(179,42)
    seen=set()
    for v in g.sets.values():seen.update(map(bytes,v['world'].astype('f')))
    for j,sp in enumerate(SPLITS):
        w,b,k=map(np.asarray,g.dp.scenarios(es(208),11+j,256,sp))
        assert not seen.intersection(map(bytes,w.astype('f'))) and len(set(map(bytes,w)))==256
        seen.update(map(bytes,w.astype('f')))
        write(out(208)/(sp+'.npz'),world=w,budget=b,keys=k)
        note(sp,w.shape,b.shape,k.shape)
if __name__=='__main__':
    import sys
    i=int(sys.argv[1])
    guard(i)
    assert i in VALID and not (out(i)/'tested').exists()
    (corners_bank if i==208 else alchemy_bank)()
    write(out(i)/'worlds.json',**{sp:digest(out(i)/(sp+'.npz')) for sp in SPLITS})
