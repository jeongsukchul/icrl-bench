"""E348. No simulator state crosses the first-action selection boundary."""
import numpy as np

BASE=('DPT','ASTEROID','Gaussian','FM')

def arms(m):
    return ('U','R') if m in BASE[:2] else ('U','R','H','B','T')

def assign(pi,score,seed,donor):
    n,k,a=pi.shape
    assert k in (1,16) and score.shape==(n,a)
    p=pi.astype(float)
    assert np.isfinite(p).all() and p.min()>=0
    np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
    p/=p.sum(-1,keepdims=True)
    rng=np.random.default_rng([seed,donor,348])
    bank=rng.integers(16,size=(n,20),dtype=np.int32)%k
    u=rng.random((n,16))
    i=np.arange(n)
    def draw(dist,noise):
        c=dist.cumsum(-1)
        c[:,-1]=1
        return (c[:,None,:]<=noise[:,:,None]).sum(-1).astype(np.int32)
    pool=draw(p.mean(1),u)
    win=score[i[:,None],pool].argmax(-1)
    first={'U':draw(p[i,bank[:,0]],u[:,:1])[:,0],'R':pool[i,win]}
    ids={'U':bank,'R':bank.copy()}
    ids['R'][:,0]=-1
    if k==16:
        rank=(p*(score-score[:,:1])[:,None,:]).sum(-1)
        ties=rank==rank.max(-1,keepdims=True)
        top=draw(ties/ties.sum(-1,keepdims=True),rng.random((n,1)))[:,0]
        action=draw(p[i,top],u[:,:1])[:,0]
        for key in ('H','B','T'):
            first[key]=action.copy()
            ix=ids[key]=bank.copy()
            ix[:,0]=top
            if key=='H':ix[:,1:]=top[:,None]
            if key=='T':ix[:,1:]=bank[:,1:2]
    return first,ids
