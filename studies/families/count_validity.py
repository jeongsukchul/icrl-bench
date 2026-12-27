"""Held-out event transport and geometric checks, excluded from action selection."""
import json
import numpy as np
from count_spec import ID, SEEDS, SOURCES, COUNTS, SPLITS, read, file, modeldir, out
from matched_report import table,row

def violations(c):
    coords=c.reshape(*c.shape[:-1],9,2)*1.5
    radii=np.array([.305]+[.18]*8)
    diff=coords[...,0,None,:]-coords[...,1:,:]
    cross=(np.linalg.norm(diff,axis=-1)<.485-1e-6).any(-1)
    broken=cross|((np.abs(coords)>1.5-radii[:,None]+1.e-6).any((-1,-2)))
    broken|=(np.linalg.norm(coords,axis=-1)<radii+.10-1.e-6).any(-1)
    for i in range(1,8):
        dist=np.linalg.norm(coords[...,i,None,:]-coords[...,i+1:,:],axis=-1)
        broken|=(dist<.36-1.e-6).any(-1)
    return broken,cross

def report():
    assert ID==159
    scores=table('Seed|Bundle|Validation BCE|Swap BCE|Ground truth 1 episode %|5 episodes %|20 episodes %|Swap 1 episode %|5 episodes %|20 episodes %')
    rates=[]
    for s in SEEDS:
        a=json.loads((modeldir(ID,s)/'validation.json').read_text())
        assert a['held']==48
        p=np.array([a['passes'][k] for k in ('true','swap')])*100
        rates.append(p)
        for i,k in enumerate(('goal','hazard')):
            scores.append(row(s,k,a['validation'][i],a['shuffled'][i],*p[:,:,i].ravel()))
    avg=np.mean(rates,axis=0)
    for i,k in enumerate(('goal','hazard')):
        scores.append(row('mean',k,'—','—',*avg[:,:,i].ravel()))
    geo=table('Split|Method|N|New combination %|Selected map constraint violation %|Goal-hazard spacing not met %|Newly caused by combination %')
    for sp in SPLITS:
        for m in SOURCES:
            for n in COUNTS:
                cells=[]
                for s in SEEDS:
                    d=read(file(s,m,n,sp))
                    z,a,e=d['selected'],d['draws'],d['errors']
                    broken,cross=violations(z)
                    new=~(a==z[:,:,None]).all(-1).any(-1)
                    ids=np.maximum(e,.5).argmin(2)
                    src=np.take_along_axis(a,ids[...,None],axis=2)
                    fresh=cross & ~violations(src)[1].any(2)
                    assert not (fresh&~new).any()
                    if m in SOURCES[:2]:assert not violations(src)[0].any()
                    cells.append([v.mean()*100 for v in [new,broken,cross,fresh]])
                geo.append(row(sp,m,n,*np.mean(cells,axis=0)))
    lines=['# E159 · Validation maps and candidate recombination','',
        'Measured on the complete histories of 48 maps per seed held out from training. The ground-truth pass rate is the fraction for which the maximum error over the whole history is at most 0.5. It does not mean the rate at which actual rollouts hold the ground truth.','',*scores,'',
        'The following is a post hoc computation. It is computed from the combination that entered the final controller in each episode. The map layout constraints are the distance from the initial point, the coordinate range, and the spacing between objects. They are separate from the rollout budget violation rate. The last column is the fraction for which the goal-hazard spacing was valid in both sources but fell short after recombination. The denominator is all episodes.','',*geo]
    (out(ID)/'validity.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':report()
