"""E369. Common exploration histories and axis-aligned action proposals."""
import numpy as np

KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
N=2048
SWAP=np.array([2,3,0,1,4],np.int32)

def histories(d):
    t=5*d
    paths=[]; acts=[]
    for split in range(2):
        g=np.random.default_rng([2040500369,d,split])
        x=np.zeros((N,t+1,2),np.int32)
        if split:x[:,0]=g.integers(d,size=(N,2))
        a=np.empty((N,t),np.int32)
        seen=np.zeros((N,d,d),bool)
        row=np.arange(N)
        for j in range(t):
            moves=g.integers(5,size=(N,8),dtype=np.int32)
            now=x[:,j,None]
            y=np.clip(now+MOVES[moves],0,d-1)
            move=(y!=now).any(-1)
            local=move&(y!=x[:,max(0,j-1),None]).any(-1)
            fresh=local&~seen[row[:,None],y[...,0],y[...,1]]
            best=(move.astype(int)+local+fresh).argmax(1)
            a[:,j]=moves[row,best]
            x[:,j+1]=y[row,best]
            seen[row,x[:,j+1,0],x[:,j+1,1]]=True
        paths.append(x);acts.append(a)
    x,a=np.stack(paths),np.stack(acts)
    return dict(pos=x,act=a,swap_pos=x[...,::-1],swap_act=SWAP[a])

def masks(pos,d):
    x=pos.reshape(-1,5*d+1,2)
    end=x[:,-1,None]+MOVES[None,:4]
    free=((end>=0)&(end<d)).all(2)&(end!=x[:,-2,None]).any(2)
    visited=(end[:,:,None]==x[:,None,1:]).all(3).any(2)
    return free,free&~visited

def scores(logits,pos,d,method):
    _,fresh=masks(pos,d)
    def cover(p,q):
        return 100*(1-((1-p)*(1-q))**4)
    if method=='Balanced':
        native=output=aligned=cover(fresh[:,:2].mean(1),fresh[:,2:].mean(1))
        axis2=np.full(len(fresh),50.)
    else:
        v=logits.reshape(-1,3,5).astype(float)
        prob=np.exp(v-v.max(-1,keepdims=True))
        prob/=prob.sum(-1,keepdims=True)
        def mass(i,order):
            return (prob[:,i,:][:,order[:4]]*fresh).sum(1).clip(0,1)
        normal=np.arange(5)
        p=mass(0,normal)
        native=cover(p,mass(1,normal))
        output=cover(p,mass(1,SWAP))
        aligned=cover(p,mass(2,SWAP))
        axis2=100*prob[:,0,2:4].sum(1)
    return {k:a.reshape(2,N) for k,a in dict(native=native,output=output,aligned=aligned,
        gain=aligned-native,match=aligned-output,axis2=axis2).items()}

def verdict(stats):
    h=stats['Hard']
    def stage(keys):
        o=[h['OOD'][k] for k in keys]
        i=[h['ID'][k] for k in keys]
        if min(v['hi'] for v in o)<2 or min(v['hi'] for v in i)<-1:return 'practical size below threshold'
        if min(v['mean'] for v in i)>=-1 and all(v['mean']>=2 and min(v['lo'],*v['seeds'])>0 for v in o):return 'supported'
        return 'on hold'
    x=stage(['FM8/gain','FM8/match'])
    y=stage(['FM8-Uniform/aligned','FM8-Point/aligned']) if x=='supported' else 'test not entered'
    return f'practical value of FM8 coordinate-frame alignment {x} · candidate-inclusion advantage over Uniform and Point {y}'
