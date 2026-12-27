"""Matched paths and feasible unvisited goal per path. No model inference."""
import numpy as np
from bridge_paths import make,MOVES
ES=2026125336

def make_paths(d,s,test):
    if d==20:
        walks=make(d,s,test,ES)
    else:
        assert d==40 and len(test)==320
        chunks=[make(d,s,block,ES+1000*j) for j,block in enumerate(np.split(test,8))]
        walks={k:np.concatenate([b[k] if k=='overlap' else b[k][::4] for b in chunks]) for k in chunks[0]}
    walks['alternate']=unvisited(d,walks,test)
    return walks

def unvisited(d,b,test):
    h=d*10
    pos=b['starts'].copy()
    u=b['actions']
    cells=test@np.array([d,1])
    seen=np.zeros((*u.shape[:2],d*d),bool)
    i,j=np.indices(u.shape[:2])
    for t in range(h):
        pos=(pos+MOVES[u[...,t]]).clip(0,d-1)
        flat=pos[...,0]*d+pos[...,1]
        for k in range(4):
            seen[i,j,flat[:,:,k]]=True
        seen[i,j,flat[:,:,4]]|=(t<b['end'][:,None])
    available=~seen[:,:,cells]
    assert available.any(2).all(),'no unvisited control'
    return test[available.argmax(2)]
