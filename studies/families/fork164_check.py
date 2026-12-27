"""Independent direct counts and tie sensitivity, without bootstrap."""
from fork164_spec import *
from itertools import combinations
for sp in SPLITS:
    for s in SEEDS:
        a=anchor(s,sp)
        fs=[dict(np.load(raw(164,s,m,sp))) for m in CODES]
        v=fs[4]
        ix=a['ix'][:,:,3:4]
        diff=np.abs(v['sum_nll']-np.take_along_axis(a['scores'][:,:,3],ix,-1)[...,0])
        top=np.sort(a['scores'][:,:,3],axis=-1)[:,:,1]
        print(sp,s,'peak abs sum diff',diff.max(),'exceed 5e-5',np.sum(diff>.0001+.00005*v['sum_nll']),'changed runner-up ordering',(v['sum_nll']>top+.0001).sum())
        totals=[]
        for i,j in combinations(range(4),2):
            u,w=fs[i],fs[j]
            r=(u['reward'].astype(float)-w['reward']).mean(2)[:,1:]
            n=(w['sum_nll']-u['sum_nll'])[:,1:]
            keep=abs(r)>1.e-6
            totals.append([((r*n>0)&keep).sum()+.5*((n==0)&keep).sum(),keep.sum(),np.sum((abs(n)<.0001+.0001*np.maximum(u['sum_nll'][:,1:],w['sum_nll'][:,1:]))&keep)])
        num,den,unstable=np.sum(totals,axis=0)
        print(sp,s,num,den,unstable,'A',num/den,'B',(fs[3]['reward']-fs[2]['reward']).sum(1).mean())
