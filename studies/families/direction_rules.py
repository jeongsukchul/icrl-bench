"""E357. Independent CPU replay of every candidate and preregistered decision."""
import numpy as np
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
MODES=('Native','Rotate')
ARMS={k+m:(k,i) for k in KINDS for i,m in enumerate(MODES)}
ARMS['Uniform']=('Uniform',2)
def rotations(seed,h,n):
    return np.random.default_rng(seed+20000).integers(4,size=(h,n),dtype=np.int32)

def verify_candidates(raw,candidates,d,seed,mode):
    assert raw.shape==candidates.shape and raw.dtype==np.uint8 and raw.max()<5
    if mode!=1:
        np.testing.assert_array_equal(raw,candidates)
        return
    for block in range(2):
        sl=(slice(None),slice(None),slice(block*16,(block+1)*16))
        commands=raw[sl]
        turn=rotations(seed+10000*block,10*d,np.prod(commands.shape[:3])).T.reshape(commands.shape[:-1])
        # Reconstruct rotation geometrically, independent of the GPU lookup.
        change=MOVES[commands]
        for q in range(3):
            change=np.where((turn>q)[...,None,None],np.stack([-change[...,1],change[...,0]],axis=-1),change)
        np.testing.assert_array_equal(MOVES[candidates[sl]],change)

def verdict(stats):
    def step(metric,controls,threshold):
        def values(sp):
            return [stats['Hard'][sp]['FM8Native-'+c+'/'+metric] for c in controls]
        o,i=values('OOD'),values('ID')
        if any(x['hi']<threshold for x in o) or any(x['hi']< -1 for x in i):
            return 'practical size not met'
        if min(x['mean'] for x in i)>=-1 and all(x['mean']>=threshold and min(x['lo'],*x['seeds'])>0 for x in o):
            return 'supported'
        return 'on hold'
    a=step('score',['FM8Rotate','Uniform'],1)
    b=step('score',['DPTNative','ASTEROIDNative','PointNative','Gaussian8Native'],1) if a=='supported' else 'test not entered'
    return f'Practical value of the FM8 training direction {a} · FM8 cumulative advantage under the same memory {b}'

def replay(d,starts,world,a,r,candidates,index):
    assert candidates.shape==a.shape+(8,) and index.shape==a.shape
    assert candidates.dtype==np.uint8 and candidates.max()<=4 and index.dtype==np.uint8 and index.max()<=8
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
        for gate in (move,local,fresh):
            ix=np.where(gate.any(1)&~hit,gate.argmax(1),ix)
        np.testing.assert_array_equal(np.where(hit,8,ix),index[...,t].ravel())
        act=np.where(hit,4,actions[rows,ix])
        np.testing.assert_array_equal(act,a[...,t].ravel())
        previous,pos=pos,(pos+MOVES[act]).clip(0,d-1)
        ok=(pos==target).all(1)
        np.testing.assert_array_equal(ok,r[...,t].ravel())
        history[rows,pos[:,0]*d+pos[:,1]]=True
        hit|=ok
    return opportunities.reshape(a.shape[:-1])
