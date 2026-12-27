"""E368. Common exploration histories and integrated action proposals."""
import numpy as np

KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
N=2048

def histories(d):
    t=5*d
    paths=[]; acts=[]
    for split in range(2):
        g=np.random.default_rng([2040400368,d,split])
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
    return dict(pos=np.stack(paths),act=np.stack(acts))

def masks(pos,d):
    x=pos.reshape(-1,5*d+1,2)
    end=x[:,-1,None]+MOVES[None,:4]
    free=((end>=0)&(end<d)).all(2)&(end!=x[:,-2,None]).any(2)
    visited=(end[:,:,None]==x[:,None,1:]).all(3).any(2)
    return free,free&~visited

def scores(logits,pos,d):
    v=logits.reshape(-1,8,5).astype(float)
    prob=np.exp(v-v.max(-1,keepdims=True))
    prob/=prob.sum(-1,keepdims=True)
    _,fresh=masks(pos,d)
    p=(prob[:,:,:4]*fresh[:,None]).sum(-1).clip(0,1)
    shared=100*(1-((1-p)**8).mean(1))
    redraw=100*(1-(1-p).prod(1))
    upper=100*p.sum(1).clip(0,1)
    assert np.all(shared<=redraw+1e-10) and np.all(redraw<=upper+1e-10)
    return {k:a.reshape(2,N) for k,a in dict(one=100*p.mean(1),shared=shared,redraw=redraw,
        gain=redraw-shared,upper=upper).items()}

def verdict(stats):
    h=stats['Hard']
    def stage(keys):
        o=[h['OOD'][k] for k in keys]
        i=[h['ID'][k] for k in keys]
        if min(v['hi'] for v in o)<2 or min(v['hi'] for v in i)<-1:return 'below practical size'
        if min(v['mean'] for v in i)>=-1 and all(v['mean']>=2 and min(v['lo'],*v['seeds'])>0 for v in o):return 'supported'
        return 'on hold'
    x=stage(['FM8/gain'])
    y=stage(['FM8-Uniform/redraw','FM8-Point/redraw']) if x=='supported' else 'test not entered'
    cap='stopped' if h['OOD']['FM8-Uniform/ceiling']['hi']<0 else 'inconclusive'
    return f'FM8 latent redraw {x} · versus uniform and Point, candidate-inclusion advantage {y} · same-bundle dependence adjustment {cap}'
