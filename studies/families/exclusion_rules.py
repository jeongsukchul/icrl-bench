"""E355 decision and independent replay of the public exclusion intervention."""
import numpy as np
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
MODES=('Base','Reject','Shift')
ARMS={k+mode:(k,i) for k in KINDS for i,mode in enumerate(MODES if k.endswith('8') else ('Base',))}
def verdict(stats):
    def get(split):
        return [stats['Hard'][split]['FM8Reject-FM8'+other+'/hit'] for other in ('Shift','Base')]
    o,i=get('OOD'),get('ID')
    decision='on hold'
    if all(t['mean']>=2 and min(t['lo'],*t['seeds'])>0 for t in o) and min(t['mean'] for t in i)>=-1:
        decision='supported'
    elif min(t['hi'] for t in o)<2 or min(t['hi'] for t in i)<-1:
        decision='below practical size'
    return decision+' · Hypothesis that replacing failed-cell samples for Hard OOD FM8 improves the discovery rate by at least 2%p against each of the two controls with limited ID loss'
def replay(d,starts,world,a,r,cells,removed,mode):
    H=a.shape[-1]
    assert cells.shape==a.shape+(16,) and removed.shape==a.shape and cells.max()<d*d
    assert cells.dtype==np.uint16 and removed.dtype==np.uint8
    seen=np.zeros((starts[...,0].size,d*d),bool)
    row=np.arange(len(seen))
    found=np.zeros(len(seen),bool)
    pos=starts.reshape(-1,2)
    target=np.broadcast_to(world[None,:,None,:],starts.shape).reshape(-1,2)
    opportunities=np.empty(a.shape,'u1')
    for t in range(H):
        z=cells[...,t,:].reshape(-1,16)
        bad=seen[row[:,None],z]
        possible=bad[:,:8]&~bad[:,8:]&~found[:,None]
        opportunities[...,t]=possible.sum(1).reshape(a.shape[:-1])
        drop=np.roll(possible,4,axis=1) if mode==2 else possible if mode==1 else np.zeros_like(possible)
        np.testing.assert_array_equal(np.packbits(drop,axis=1,bitorder='little')[:,0],removed[...,t].ravel())
        pos=(pos+MOVES[a[...,t].ravel()]).clip(0,d-1)
        hit=(pos==target).all(1)
        np.testing.assert_array_equal(hit,r[...,t].ravel())
        found|=hit
        seen[row,pos[:,0]*d+pos[:,1]]=~hit
    return opportunities
