"""E352. First public reward triggers a single action handoff."""
import numpy as np

MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
CROSS={'AF':('ASTEROID','FM8'),'FA':('FM8','ASTEROID')}
ARMS=(*KINDS,*CROSS)

def override(m,data):
    a,r=data['DPT']
    t=np.arange(a.shape[-1])
    end=np.where(r.any(-1),r.argmax(-1),a.shape[-1])[...,None]
    acts=np.where(t<=end,a.astype(np.int32),-1).astype(np.int32)
    if m in CROSS:
        acts=np.where(t==end+1,data[CROSS[m][0]][0],acts)
    return acts

def contrasts(w):
    a,f,af,fa=[w[m] for m in ('ASTEROID','FM8','AF','FA')]
    g=a-f
    b=((af-f)+(a-fa))/2
    return dict(G=g,B=b,C=g-b,M=b-g/2,AFminusFF=af-f,AAminusFA=a-fa)

def verdict(st):
    q=st['Hard']['OOD']
    g,m=q['G'],q['M']
    out='on hold'
    if (min(q['counts'])>=30 and q['goals']>=20 and g and m
        and g['mean']>=1 and min(g['lo'],*g['seeds'])>0):
        if min(m['lo'],*m['seeds'])>0:out='supported'
        elif max(m['hi'],*m['seeds'])<0:out='rejected'
    return out+' · Hypothesis that one action right after the first reward of Hard OOD DPT explains at least half of the 32-step reward difference between ASTEROID and FM8'
