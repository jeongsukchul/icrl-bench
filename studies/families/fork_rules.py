"""E370. Matched public histories and exhaustive short-horizon exploration."""
import numpy as np

KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
N=2048
PAIRS=N//2
BATCH=4096

def options(x,d):
    y=x[:,-1,None]+MOVES[None,:4]
    ok=((y>=0)&(y<d)).all(2)&(y!=x[:,-2,None]).any(2)
    visited=(y[:,:,None]==x[:,None,1:]).all(3).any(2)
    return ok&~visited

def collection(g,d,split):
    t=5*d
    x=np.zeros((BATCH,t+1,2),np.int32)
    if split:x[:,0]=g.integers(d,size=(BATCH,2))
    a=np.empty((BATCH,t),np.int32)
    seen=np.zeros((BATCH,d,d),bool)
    row=np.arange(BATCH)
    for j in range(t):
        moves=g.integers(5,size=(BATCH,8),dtype=np.int32)
        now=x[:,j,None]
        y=np.clip(now+MOVES[moves],0,d-1)
        move=(y!=now).any(-1)
        local=move&(y!=x[:,max(0,j-1),None]).any(-1)
        fresh=local&~seen[row[:,None],y[...,0],y[...,1]]
        best=(move.astype(int)+local+fresh).argmax(1)
        a[:,j]=moves[row,best]
        x[:,j+1]=y[row,best]
        seen[row,x[:,j+1,0],x[:,j+1,1]]=True
    return x,a

def matched(d,split):
    g=np.random.default_rng([2040600370,d,split])
    pending={};rows=[]
    for b in range(8):
        x,a=collection(g,d,split)
        ok=options(x,d)
        for i in np.flatnonzero(ok.sum(1)>=2):
            key=(x[i,-2:].tobytes(),ok[i].tobytes())
            row=(x[i].copy(),a[i].copy(),b*BATCH+i)
            if key in pending:
                rows.extend([pending.pop(key),row])
                if len(rows)==N:return tuple(map(np.stack,zip(*rows)))
            else:pending[key]=row
    raise ValueError('insufficient matched histories')

def histories(d):
    x,a,idx=map(np.stack,zip(*(matched(d,sp) for sp in range(2))))
    return dict(pos=x,act=a,source=idx)

def branch_values(x,d):
    # Bit sets encode the full visited set for each possible continuation.
    bits=[1<<i for i in range(d*d)]
    nbr=[]
    for i in range(d*d):
        u,v=divmod(i,d)
        nbr.append([(a*d+b,k) for k,(a,b) in enumerate(((u+1,v),(u-1,v),(u,v+1),(u,v-1)))
                    if 0<=a<d and 0<=b<d])
    def visit(now,prev,seen,n):
        fresh=[j for j,_ in nbr[now] if j!=prev and not seen&bits[j]]
        if n==1:return int(bool(fresh))
        choices=fresh or [j for j,_ in nbr[now] if j!=prev]
        return bool(fresh)+sum(visit(j,now,seen|bits[j],n-1) for j in choices)/len(choices)
    values=np.zeros((len(x),4))
    degree=np.full(values.shape,-1,np.int32)
    for row,path in enumerate(x[:,:,0]*d+x[:,:,1]):
        seen=sum(bits[j] for j in set(path[1:]))
        for j,k in nbr[path[-1]]:
            if j==path[-2] or seen&bits[j]:continue
            degree[row,k]=sum(not seen&bits[z] for z,_ in nbr[j])
            values[row,k]=1+visit(j,path[-1],seen|bits[j],7)
    return values,degree

def table(pos,d):
    v,deg=map(np.stack,zip(*(branch_values(x,d) for x in pos)))
    for j in range(2):
        ok=options(pos[j],d)
        np.testing.assert_array_equal(ok,deg[j]>=0)
        np.testing.assert_array_equal(ok[::2],ok[1::2])
        np.testing.assert_array_equal(pos[j,::2,-2:],pos[j,1::2,-2:])
        assert ok.sum(1).min()>=2 and v[j][ok].min()>=1 and v[j].max()<=8
    return dict(values=v,degree=deg)

def scores(logits,values,degree,method):
    ok=degree>=0
    if method=='Uniform':w=ok.astype(float)
    elif method=='Degree':w=(degree==degree.max(-1,keepdims=True)).astype(float)
    else:
        l=np.where(ok,logits[...,:4].astype(float),-np.inf)
        w=np.exp(l-l.max(-1,keepdims=True))
    w/=w.sum(-1,keepdims=True)
    def pair(x):return (x[:,::2]+x[:,1::2])*.5
    own=pair((w*values).sum(-1))
    swap=pair((w[:,np.arange(N)^1]*values).sum(-1))
    best=pair(values.max(-1))
    common=pair(values).max(-1)
    assert np.all(best>=common-1e-12) and np.all(best>=own-1e-12)
    return dict(own=own,swap=swap,gain=own-swap,best=best,common=common,room=best-common)

def verdict(stats):
    h=stats['Hard']
    def stage(keys):
        o=[h['OOD'][k] for k in keys]
        i=[h['ID'][k] for k in keys]
        if min(v['hi'] for v in o)<.08 or min(v['hi'] for v in i)<-.04:return 'below practical size'
        if min(v['mean'] for v in i)>=-.04 and all(v['mean']>=.08 and min(v['lo'],*v['seeds'])>0 for v in o):return 'supported'
        return 'on hold'
    x=stage(['FM8/gain','FM8-Uniform/own'])
    y=stage(['FM8-'+m+'/own' for m in ('Degree','Point','Gaussian8','DPT','ASTEROID')]) if x=='supported' else 'test not entered'
    return f'Practical value of FM8 history discrimination {x} · on the same candidates, follow-up search advantage {y}'
