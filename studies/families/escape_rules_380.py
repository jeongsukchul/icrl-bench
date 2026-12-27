"""E380: paired return and discovery after exhausting adjacent locations."""
import numpy as np
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
MODES=('Native','Escape')
ARMS={k+m:(k,i) for k in (*KINDS,'Uniform') for i,m in enumerate(MODES)}
PRIMARY='UniformEscape-UniformNative'
def verdict(stats):
    def stage(keys):
        support=True
        for key,minval in keys:
            i,o=[stats['Hard'][sp][key] for sp in ('ID','OOD')]
            if o['hi']<minval or i['hi']< -1:return 'below practical size'
            support &= o['mean']>=minval and min(o['lo'],*o['seeds'])>0 and i['mean']>=-1
        return 'supported' if support else 'on hold'
    a=stage([(PRIMARY+'/score',1),(PRIMARY+'/hit',2)])
    b=stage([('FM8Escape-'+k+'Escape/score',1) for k in ('Uniform','DPT','ASTEROID','Point','Gaussian8')]) if a=='supported' else 'test not entered'
    return f'Practical value of failure memory one step ahead at a blocked position {a} · FM8 cumulative advantage under the same rule {b}'

def replay(d,starts,world,a,r,candidates,index,mode):
    assert candidates.shape==a.shape+(8,) and index.shape==a.shape
    assert candidates.dtype==np.uint8 and candidates.max()<=4 and index.dtype==np.uint8 and index.max()<=8
    pos=starts.reshape(-1,2).copy()
    previous=pos.copy()
    rows=np.arange(len(pos))
    hit=np.zeros(len(pos),bool)
    history=np.zeros((len(pos),d*d),bool)
    target=np.broadcast_to(world[None,:,None,:],starts.shape).reshape(-1,2)
    opportunities=np.zeros(len(pos),int)
    cells=np.indices((d,d)).reshape(2,-1).T
    adj=(cells[:,None,:]+MOVES[:4]).clip(0,d-1)
    edge=adj[:,:,0]*d+adj[:,:,1]
    for t in range(a.shape[-1]):
        actions=candidates[...,t,:].reshape(-1,8)
        xy=(pos[:,None]+MOVES[actions]).clip(0,d-1)
        move=(xy!=pos[:,None]).any(-1)
        local=move&(xy!=previous[:,None]).any(-1)
        loc=xy[:,:,0]*d+xy[:,:,1]
        fresh=local&~history[rows[:,None],loc]
        ix=np.zeros(len(pos),int)
        for gate in (move,local,fresh):
            ix=np.where(gate.any(1)&~hit,gate.argmax(1),ix)
        if t+1<a.shape[-1]:
            here=pos[:,0]*d+pos[:,1]
            trapped=(history[rows[:,None],edge[here]]|(edge[here]==here[:,None])).all(1)
            use=rows[trapped&~hit&local.any(1)]
            exit_ok=local[use]&(~history[use[:,None,None],edge[loc[use]]]).any(2)
            alt=use[exit_ok.any(1)]
            choice=exit_ok[exit_ok.any(1)].argmax(1)
            opportunities[alt]+=choice!=ix[alt]
            if mode:ix[alt]=choice
        np.testing.assert_array_equal(np.where(hit,8,ix),index[...,t].ravel())
        act=np.where(hit,4,actions[rows,ix])
        np.testing.assert_array_equal(act,a[...,t].ravel())
        previous,pos=pos,(pos+MOVES[act]).clip(0,d-1)
        ok=(pos==target).all(1)
        np.testing.assert_array_equal(ok,r[...,t].ravel())
        history[rows,pos[:,0]*d+pos[:,1]]=True
        hit|=ok
    return opportunities.reshape(a.shape[:-1])
