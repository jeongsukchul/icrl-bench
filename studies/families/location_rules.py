"""E351. Paired DarkRoom paths. No policy imports."""
import numpy as np
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],np.int32)
KINDS=('DPT','ASTEROID','Point','Gaussian8','FM8')
def arms(k):
    return ('Same','Both') if k in KINDS[:2] else ('Same','Both','Z','Read')
ARMS=[k+a for k in KINDS for a in arms(k)]

def pairs(goals):
    import networkx as nx
    assert nx.__version__=='3.4.2'
    graph=nx.Graph()
    for i,x in enumerate(goals):
        for j,y in enumerate(goals[:i]):
            gap=int(abs(x-y).sum())
            if (x==y).sum()==1 and gap%2==0:graph.add_edge(j,i,weight=gap)
    return np.asarray(sorted(sorted(e) for e in nx.max_weight_matching(graph,maxcardinality=True)))

def walk(d,targets,number,order,count=8,h=None):
    """Stage 0 -> 1 -> 2 in the requested order, 3 is an absorbing rejection."""
    if h is None:h=10*d
    a,b=np.asarray(targets)[[order,1-order]]@np.array([d,1])
    n=d*d
    grid=np.indices((d,d)).reshape(2,-1).T
    dest=(grid[:,None]+MOVES).clip(0,d-1)@np.array([d,1])
    stage=np.repeat(np.arange(3)[:,None],n,axis=1)
    stage[:,a]=[1,3,3];stage[:,b]=[3,2,3]
    edge=(n*stage[:,dest]+dest).reshape(3*n,5).clip(max=3*n)
    prob=np.zeros((h+1,3*n+1))
    prob[0,2*n:3*n]=1
    for t in range(h):
        prob[t+1,:3*n]=prob[t,edge].sum(1)*.2
    assert prob[h,0]>0
    rng=np.random.default_rng([2039600351,d,number,order])
    state=np.zeros(count,int)
    acts=np.empty((count,h),np.int32)
    for t in range(h):
        nxt=edge[state]
        p=prob[h-1-t,nxt].cumsum(1)
        assert (p[:,-1]>0).all()
        act=(rng.random((count,1))*p[:,4:]>=p).sum(1)
        state=nxt[np.arange(count),act]
        acts[:,t]=act
    assert (state//n==2).all()
    return acts

def design(d,goals):
    ids=pairs(goals)
    g=goals[ids].astype(np.int32)
    assert len(g)=={10:7,20:38}[d] and len(np.unique(ids))==ids.size
    acts=np.array([np.concatenate([walk(d,x,i,o) for o in range(2)]) for i,x in enumerate(g)])
    mid=g.sum(1)//2
    return dict(world=g,ids=ids,paths=acts,starts=np.stack([np.zeros_like(mid),mid]))

def verdict(st):
    d=st['Hard']['OOD']
    x=[(d['FM8/Z/direction'],5),(d['FM8/Z/return_pct'],1)]
    if any(a['hi']<gate for a,gate in x):v='below threshold'
    elif all(a['mean']>=gate and min(a['lo'],*a['seeds'])>0 for a,gate in x):v='supported'
    else:v='on hold'
    return v+' · Reward-position matching of the Hard controlled OOD FM8 estimator improves both the first direction and the return reward'
