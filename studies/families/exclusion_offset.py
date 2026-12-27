"""Post hoc. Pair after-success episodes by the observable hit's error vs hidden y."""
from route_evidence import SEEDS,SPLITS,raw
import numpy as np

for sp in SPLITS:
    data = []
    for s in SEEDS:
        with np.load(raw(144,s,'PosteriorWrite',sp)) as w, np.load(raw(144,s,'PosteriorAll',sp)) as a:
            first = w['success'].argmax(1)
            mask = (np.arange(20)>first[:,None])&w['success'].any(1)[:,None]
            yt = w['world'][:,1,None]
            err = np.abs(w['executed'][...,3]-yt)
            err2 = np.abs(a['executed'][...,3]-yt)
            data.append(np.array([x[mask] for x in (err,err2,w['reward'],a['reward'],w['cost'],a['cost'])]))
    z = np.concatenate(data,1)
    print(sp,'offset lower, upper, n, abs y Write/All, success Write/All, cost=violation Write/All')
    for lo,hi in [(0.,1.),(0.,.115/2),(.115/2,1.)]:
        y = z[:,(z[0]>=lo)&(z[0]<hi)]
        print(lo,hi,y.shape[1],y.mean(1).round(5))
