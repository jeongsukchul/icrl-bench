"""DarkRoom independent versus temporally coupled draws."""
import numpy as np
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
MODES=('Base','Hold','Mode','Both','Search')
ARMS={k+mode:(k,i) for k in KINDS for i,mode in enumerate(MODES if k.endswith('8') else ('Base',))}
def eligible(r):
    return np.where(r.any(-1),r.argmax(-1)+1,r.shape[-1])
def verdict(stats):
    o=stats['Hard']['OOD']
    z=o['FM8Hold-Base/window']
    x=o['FM8Hold-Base/score']
    y=stats['Hard']['ID']['FM8Hold-Base/score']
    v='보류'
    if min(o['FM8counts'])>=30 and o['FM8goals']>=20 and z:
        if z['mean']>=4 and min(z['lo'],*z['seeds'],x['lo'])>0 and y['mean']>=-1:v='지지'
        elif z['hi']<4 or x['hi']<=0 or y['hi']< -1:v='기각'
    return v+' · FM8 발견 후 생성 잡음 유지로 Hard OOD 32단계 4점 이상 개선 및 전체 OOD 개선·ID 손실 제한 가설'
