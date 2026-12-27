import numpy as np
BASE=('DPT','ASTEROID','Gaussian','FM')
def arms(m):return ('U',) if m in BASE[:2] else ('U','F')

def surprises(tokens,queries,actions):
    """First previously unobserved moving edge, with two later queries available."""
    n=len(actions)
    q=np.concatenate((tokens[:,:,:41],queries),axis=1)
    a=np.concatenate((tokens[:,:,41:81].argmax(2),actions),axis=1)
    slot,col=np.divmod(a-1,13)
    pos=np.arange(n)[:,None]; t=np.arange(200)
    stones=q[:,:,:15].reshape(n,200,3,5)
    stone=stones[pos,t,slot,:4]
    nxt=stones[pos,np.minimum(t+1,199),slot,:4]
    color=np.rint(3*(q[pos,t,15+2*(col-1)]+1)).astype(int)
    valid=(a>0)&(col>0)&(t%20!=19)
    moved=np.any(stone!=nxt,axis=2)
    event=np.full(n,-1,np.int32)
    for j in range(180,198):
        prior=(valid[:,:j]&(color[:,:j]==color[:,j,None])&np.all(stone[:,:j]==stone[:,j,None],axis=2)).any(1)
        event[(event<0)&valid[:,j]&moved[:,j]&~prior]=j-180
    return event

def metrics(z,m):
    q=z['query']
    ev=z['event']
    h,b=np.indices(ev.shape)
    t=ev+2
    yes=ev>=0
    def at(v):return np.where(yes,v[h,b,t],0.)
    def tv(a,b):
        def norm(u):
            x=z[u].astype(float)
            assert np.isfinite(x).all() and x.min()>=0
            np.testing.assert_allclose(x.sum(-1),1,atol=1e-6)
            return x/x.sum(-1,keepdims=True)
        return .5*np.abs(norm(a)-norm(b)).sum(-1)
    change=tv('fixed','fresh')
    direct=tv('fresh','without_direct')
    latent=tv('fresh','without_latent')
    width=18*np.minimum((q[:,:,:,4:15:5]==0).sum(-1),20-np.arange(20))
    return dict(bound=(width*change).sum(-1),TV=change.mean(-1),event_rate=yes.astype(float),
                event_refresh=at(change),event_direct=at(direct),event_latent=at(latent),
                event_bound=at(width*latent))
