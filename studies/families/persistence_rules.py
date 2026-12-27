"""First naturally repeated public reward. No privileged goal input."""
import numpy as np

MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
DONORS={'A':'ASTEROID','F':'FM8'}
ARMS=tuple(prefix+k for prefix,donor in DONORS.items() for k in (donor,*[m for m in KINDS if m!=donor]))

def trigger(r):
    twice=r[...,1:] & r[...,:-1]
    return np.where(twice.any(-1),twice.argmax(-1)+2,r.shape[-1])

def replay(a,r):
    return np.where(np.arange(r.shape[-1])<trigger(r)[...,None],a.astype(np.int32),-1)

def measures(r):
    # A recovery after the first failure can itself be followed by another failure.
    fail=(~r).cumsum(-1)
    streak=(fail==0).sum(-1).astype(float)
    back=(fail>0)&r
    first=np.where(back.any(-1),back.argmax(-1),r.shape[-1])
    tail=np.arange(r.shape[-1])>=first[...,None]
    length=(np.logical_and.accumulate(r|~tail,axis=-1)&tail).sum(-1)
    return dict(window=r.sum(-1,dtype=float),streak=streak,exit=(streak<32)*1.,
                back=back.any(-1)*1.,reentry=length*1.,recovered=back.sum(-1,dtype=float))

def verdict(stats):
    q=stats['Hard']['OOD']
    metrics=[q[p+'ASTEROID-FM8/'+k] for p in DONORS for k in ('window','streak')]
    v='on hold'
    if all(min(q[p+'counts'])>=30 and q[p+'goals']>=20 for p in DONORS) and all(metrics):
        if all(t['mean']>=4 and min(t['lo'],*t['seeds'])>0 for t in metrics):v='supported'
        elif any(t['hi']<4 for t in metrics):v='rejected'
    return v+' · hypothesis that on Hard OOD, for both collectors, ASTEROID exceeds FM8 by at least 4 each in the 32-step reward and the consecutive reward before the first exit'
