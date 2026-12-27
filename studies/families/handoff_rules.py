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
    out='보류'
    if (min(q['counts'])>=30 and q['goals']>=20 and g and m
        and g['mean']>=1 and min(g['lo'],*g['seeds'])>0):
        if min(m['lo'],*m['seeds'])>0:out='지지'
        elif max(m['hi'],*m['seeds'])<0:out='기각'
    return out+' · Hard OOD DPT 첫 보상 직후 한 행동이 ASTEROID와 FM8의 32단계 보상 차이 절반 이상을 설명한다는 가설'
