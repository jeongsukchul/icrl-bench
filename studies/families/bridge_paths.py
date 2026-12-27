"""Conditional DarkRoom random walks. Only the path builder sees the goal."""
import numpy as np
MOVES=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]],'i')
def sample(rng,mass):
    c=mass.cumsum(1)
    assert (c[:,-1]>0).all()
    return (c<=rng.random((len(c),1))*c[:,[-1]]).sum(1)

def make(d,s,targets,eval_seed):
    rng=np.random.default_rng([eval_seed,d,s])
    n=len(targets)
    h=d*10
    cells=np.indices((d,d)).reshape(2,-1).T
    goal=targets@np.array([d,1])
    assert goal.min()>0 and len(np.unique(goal))==n
    # Symmetric transition kernel including repeated self loops at boundaries.
    adj=(cells[:,None]+MOVES).clip(0,d-1)@np.array([d,1])
    idx=np.arange(n)
    p=np.zeros((h+1,2,n,d*d))
    p[0,0,:,0]=1
    p[0,1,:,1:]=1/(d*d-2)
    p[0,1,idx,goal]=0
    for t in range(1,h+1):
        p[t]=sum(p[t-1][:,:,adj[:,a]] for a in range(5))*.2
        p[t,:,idx,goal]=0
    # For a hit the preceding cell is a distinct neighbour, so self loops have zero mass.
    rev=np.array([1,0,3,2,4])
    pred=adj[goal][:,rev]
    hit=p[:h-1,:,idx[:,None],pred]*.2
    assert hit.shape==(h-1,2,n,5)
    np.testing.assert_allclose(hit.sum((0,3))+p[h-1].sum(2),1,atol=1.e-12)
    shared=hit.min(1).transpose(1,0,2).reshape(n,-1)
    g=np.repeat(idx,4)
    event=sample(rng,shared[g])
    end=event//5+1
    last=event%5
    def paths(b):
        # Four complete failed walks, then the approach up to the common predecessor.
        r=np.tile(g,5)
        tail=np.r_[sample(rng,p[h,b,r[:4*len(g)]]),pred[g,last]]
        L=np.r_[np.full(4*len(g),h),end-1]
        actions=np.full((len(r),h),4,'u1')
        for t in range(h,0,-1):
            take=np.flatnonzero(L>=t)
            y=tail[take]
            neigh=adj[y]
            k=sample(rng,p[t-1,b,r[take,None],neigh])
            x=neigh[np.arange(len(take)),k]
            actions[take,t-1]=np.where(x==y,k,rev[k])
            tail[take]=x
        actions[np.arange(len(g))-len(g),end-1]=last
        return cells[tail].reshape(5,-1,2).transpose(1,0,2),actions.reshape(5,-1,h).transpose(1,0,2)
    walks=[paths(b) for b in range(2)]
    def cross(k):
        return np.stack([np.concatenate((a[k][:,:4],b[k][:,4:]),axis=1)
                         for a in walks for b in walks],axis=1)
    return dict(starts=cross(0).astype('i'),actions=cross(1),end=end,last=last,
                goals=targets[g],overlap=shared.sum(1))
