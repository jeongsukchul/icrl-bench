"""Sensitivity to boundary masses, with identical draws and bandwidth before/after."""
from screen_spec import *
from results import csvout
D=REPO/'research/evidence/20261220_adaptation'
rows=[]
for s in SEEDS:
 for a in models:
    z=np.load(D/f'unclipped-{s}-{a}.npz')['raw']
    assert z.shape==(82,20,32,32)
    for i,v in enumerate(z.transpose(3,0,1,2)):
        before=peaks(v);after=peaks(v.clip(-1,1))
        for k in range(20):
            rows.append(dict(seed=s,est=a,dim=i,k=k+1,before=before[:,k].mean()*100,
                             after=after[:,k].mean()*100,clipped=(abs(v[:,k])>1).mean()*100))
csvout(D/'clip.csv',rows)
for a in models:
 for first in (True,False):
    matched=[r for r in rows if r['est']==a and (not first or r['dim']==0)]
    print(a,first,[np.mean([r[key] for r in matched]) for key in ('before','after','clipped')])
