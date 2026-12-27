"""E384: equal command support."""
import numpy as np
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
MODES=('Rank','Tail')
ARMS={k+m:(k,i) for k in (*KINDS,'Uniform') for i,m in enumerate(MODES) if k!='Uniform' or i==0}
PRIMARY='FM8Rank-FM8Tail'
def verdict(stats):
    def stage(keys):
        support=True
        for key,minval in keys:
            i,o=[stats['Hard'][sp][key] for sp in ('ID','OOD')]
            if o['hi']<minval or i['hi']< -1:return 'practical size not met'
            support &= o['mean']>=minval and min(o['lo'],*o['seeds'])>0 and i['mean']>=-1
        return 'supported' if support else 'on hold'
    a=stage([(PRIMARY+'/score',1),(PRIMARY+'/hit',2)])
    b=stage([('FM8Rank-'+k+'Rank/score',1) for k in ('Uniform','DPT','ASTEROID','Point','Gaussian8')]) if a=='supported' else 'test not entered'
    return f'Hard OOD value of FM8 follow-up proposals after the same first command {a} · FM8 cumulative advantage at the same command count {b}'

def replay(d,starts,world,a,r,candidates,index,mode):
    assert candidates.shape==a.shape+(3,) and index.shape==a.shape
    assert candidates.dtype==np.uint8 and candidates.max()<=4 and index.dtype==np.uint8 and index.max()<=8
    pos=starts.reshape(-1,2).copy()
    previous=pos.copy()
    rows=np.arange(len(pos))
    hit=np.zeros(len(pos),bool)
    history=np.zeros((len(pos),d*d),bool)
    target=np.broadcast_to(world[None,:,None,:],starts.shape).reshape(-1,2)
    opportunities=np.zeros(len(pos),int)
    for t in range(a.shape[-1]):
        actions=candidates[...,t,:].reshape(-1,3)
        xy=(pos[:,None]+MOVES[actions]).clip(0,d-1)
        move=(xy!=pos[:,None]).any(-1)
        local=move&(xy!=previous[:,None]).any(-1)
        loc=xy[:,:,0]*d+xy[:,:,1]
        fresh=local&~history[rows[:,None],loc]
        ix=np.zeros(len(pos),int)
        for gate in (move,local,fresh):
            ix=np.where(gate.any(1)&~hit,gate.argmax(1),ix)
        opportunities+=(~hit)&fresh.any(1)
        np.testing.assert_array_equal(np.where(hit,8,ix),index[...,t].ravel())
        act=np.where(hit,4,actions[rows,ix])
        np.testing.assert_array_equal(act,a[...,t].ravel())
        previous,pos=pos,(pos+MOVES[act]).clip(0,d-1)
        ok=(pos==target).all(1)
        np.testing.assert_array_equal(ok,r[...,t].ravel())
        history[rows,pos[:,0]*d+pos[:,1]]=True
        hit|=ok
    return opportunities.reshape(a.shape[:-1])
