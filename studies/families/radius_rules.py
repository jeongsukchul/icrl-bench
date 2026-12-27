"""E371. Matched public histories and exhaustive short-horizon exploration."""
import numpy as np

KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
N=2048
PAIRS=N//2
BATCH=4096

def local_info(x,d):
    offsets=[(a,b) for a in range(-2,3) for b in range(-2,3) if abs(a)+abs(b)<=2]
    loc=x[:,-1,None]+np.array(offsets)
    row=np.arange(len(x))[:,None]
    seen=np.zeros((len(x),d*d),bool)
    seen[row,x[:,1:,0]*d+x[:,1:,1]]=True
    mask=((loc<0)|(loc>=d)).any(-1)|seen[row,(loc[...,0]*d+loc[...,1]).clip(0,d*d-1)]
    degree=[]
    for m in MOVES[:4]:
        valid=~mask[:,offsets.index(tuple(m))]&(x[:,-1]+m!=x[:,-2]).any(1)
        n=(~mask[:,[offsets.index(tuple(m+k)) for k in MOVES[:4]]]).sum(1)
        degree.append(np.where(valid,n,-1))
    return mask,np.stack(degree,axis=1)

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
    g=np.random.default_rng([2040700371,d,split])
    pending={};rows=[]
    for b in range(24):
        x,a=collection(g,d,split)
        mask,deg=local_info(x,d)
        ok=(deg>0)&(deg==deg.max(1,keepdims=True))
        for i in np.flatnonzero(ok.sum(1)>=2):
            key=(x[i,-2:].tobytes(),mask[i].tobytes())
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
        if n==1:return (int(bool(fresh)),)*2
        choices=fresh or [j for j,_ in nbr[now] if j!=prev]
        children={j:visit(j,now,seen|bits[j],n-1) for j in choices}
        a=sum(t[0] for t in children.values())/len(choices)
        target=2*now-prev
        b=children[target][1] if target in children else sum(t[1] for t in children.values())/len(choices)
        return bool(fresh)+a,bool(fresh)+b
    def size(j,blocked):
        cells={j}
        for _ in range(3):
            cells.update({z for a in cells for z,_ in nbr[a] if not blocked&bits[z]})
        return len(cells)
    _,degree=local_info(x,d)
    values=np.zeros(degree.shape)
    inertia=np.zeros_like(values)
    reach=np.full(degree.shape,-1)
    open_size=reach.copy()
    for row,path in enumerate(x[:,:,0]*d+x[:,:,1]):
        seen=sum(bits[j] for j in set(path[1:]))
        for j,k in nbr[path[-1]]:
            if degree[row,k]<=0 or degree[row,k]!=degree[row].max():continue
            reach[row,k]=size(j,seen)
            open_size[row,k]=size(j,bits[path[-1]])
            a,b=visit(j,path[-1],seen|bits[j],7)
            values[row,k],inertia[row,k]=1+a,1+b
    return values,inertia,reach,open_size,degree

def table(pos,d):
    v,t,r,o,g=map(np.stack,zip(*(branch_values(x,d) for x in pos)))
    for j in range(2):
        mask,_=local_info(pos[j],d)
        for a in [mask,g[j],pos[j,:,-2:],o[j]]:
            np.testing.assert_array_equal(a[::2],a[1::2])
        ok=r[j]>0
        assert ok.sum(1).min()>=2 and (o[j]>=r[j]).all()
        for q in (v,t):assert q[j][ok].min()>=1 and q[j].max()<=8
    return dict(values=v,inertia=t,reach=r,open_size=o,degree=g)

def scores(logits,method,values,inertia,reach,open_size,degree):
    ok=reach>0
    if method=='Uniform':w=ok.astype(float)
    elif method in ('Reach','Open'):
        size=reach if method=='Reach' else open_size
        w=(size==size.max(-1,keepdims=True)).astype(float)
    else:
        l=np.where(ok,logits[...,:4].astype(float),-np.inf)
        w=np.exp(l-l.max(-1,keepdims=True))
    w/=w.sum(-1,keepdims=True)
    def pair(x):return (x[:,::2]+x[:,1::2])*.5
    result={}
    for p,v in [('',values),('straight_',inertia)]:
        own=pair((w*v).sum(-1))
        swap=pair((w[:,np.arange(v.shape[1])^1]*v).sum(-1))
        best=pair(v.max(-1))
        common=pair(v).max(-1)
        assert np.all(best>=common-1e-12) and np.all(best>=own-1e-12)
        result['straight' if p else 'own']=own
        for k,a in dict(swap=swap,gain=own-swap,best=best,common=common,room=best-common).items():
            result[p+k]=a
    return result

def contrasts(m,controls):
    return [m+'/'+k for k in ('gain','straight_gain')]+[m+'-'+c+'/'+k for c in controls for k in ('own','straight')]

def verdict(stats):
    h=stats['Hard']
    def stage(keys):
        o=[h['OOD'][k] for k in keys]
        i=[h['ID'][k] for k in keys]
        if min(v['hi'] for v in o)<.08 or min(v['hi'] for v in i)<-.04:return 'below practical size'
        if min(v['mean'] for v in i)>=-.04 and all(v['mean']>=.08 and min(v['lo'],*v['seeds'])>0 for v in o):return 'supported'
        return 'on hold'
    x=stage(contrasts('Reach',['Uniform','Open']))
    y=stage(contrasts('FM8',['Reach','Open','Uniform','Point','Gaussian8','DPT','ASTEROID'])) if x=='supported' else 'test not entered'
    return f'value of distant history {x} · under the two follow-up rules, FM8 advantage {y}'
