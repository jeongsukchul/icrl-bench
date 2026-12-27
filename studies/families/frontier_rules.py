"""E356. Independent CPU replay of every candidate and preregistered decision."""
import numpy as np
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
MODES=('Base','Move','Local','Fresh')
ARMS={k+m:(k,i) for k in KINDS for i,m in enumerate(MODES)}
def verdict(stats):
    def step(metric,controls,threshold):
        def values(sp):
            return [stats['Hard'][sp]['FM8Fresh-'+c+'/'+metric] for c in controls]
        o,i=values('OOD'),values('ID')
        if any(x['hi']<threshold for x in o) or any(x['hi']< -1 for x in i):
            return 'below practical size'
        if min(x['mean'] for x in i)>=-1 and all(x['mean']>=threshold and min(x['lo'],*x['seeds'])>0 for x in o):
            return 'supported'
        return 'on hold'
    a=step('hit',['FM8Local','FM8Base'],2)
    b=step('score',['FM8Local','DPTFresh','ASTEROIDFresh','PointFresh','Gaussian8Fresh'],1) if a=='supported' else 'test not entered'
    return f'FM8 discovery rate based on failure history {a} · cumulative Return advantage under the same selection criterion {b}'

def replay(d,starts,world,a,r,candidates,index,mode):
    assert candidates.shape==a.shape+(8,) and index.shape==a.shape
    assert candidates.dtype==np.uint8 and candidates.max()<=4 and index.dtype==np.uint8 and index.max()<8
    pos=starts.reshape(-1,2)
    previous=pos.copy()
    rows=np.arange(len(pos))
    hit=np.zeros(len(pos),bool)
    history=np.zeros((len(pos),d*d),bool)
    target=np.broadcast_to(world[None,:,None,:],starts.shape).reshape(-1,2)
    opportunities=np.zeros(len(pos),int)
    for t in range(a.shape[-1]):
        actions=candidates[...,t,:].reshape(-1,8)
        xy=(pos[:,None]+MOVES[actions]).clip(0,d-1)
        move=(xy!=pos[:,None]).any(-1)
        local=move&(xy!=previous[:,None]).any(-1)
        fresh=local&~history[rows[:,None],xy[...,0]*d+xy[...,1]]
        opportunities+=(~hit)&fresh.any(1)&~fresh[rows,local.argmax(1)]
        ix=np.zeros(len(pos),int)
        for gate in (move,local,fresh)[:mode]:
            ix=np.where(gate.any(1)&~hit,gate.argmax(1),ix)
        np.testing.assert_array_equal(ix,index[...,t].ravel())
        np.testing.assert_array_equal(actions[rows,ix],a[...,t].ravel())
        previous,pos=pos,xy[rows,ix]
        ok=(pos==target).all(1)
        np.testing.assert_array_equal(ok,r[...,t].ravel())
        history[rows,pos[:,0]*d+pos[:,1]]=True
        hit|=ok
    return opportunities.reshape(a.shape[:-1])
