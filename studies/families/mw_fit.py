"""Two matched XY history regressors. The test-time input never includes the target."""
from common import *
from functools import lru_cache
W=ROOT/'models/E28'
def fit():
    import torch
    from torch import nn
    torch.set_num_threads(1)
    archive=np.load(W/'train-collect-31.npz')
    history=archive['summary']
    assert history.shape==(50,10,12)
    x=np.tril(np.ones((10,10),np.float32),-1)[None,:,:,None]*history[:,None]
    y=(archive['targets']-[0.,.85])/[.1,.05]
    x=torch.tensor(x.reshape(500,-1),dtype=torch.float32)
    y=torch.tensor(y.reshape(500,2),dtype=torch.float32)
    for s in [42,43,44]:
        for kind in ['gaussian','fm']:
            path=W/f'net-{kind}-{s}.npz'
            if path.exists():continue
            start=time.perf_counter()
            torch.manual_seed(s)
            net=nn.Sequential(nn.Linear(120+(3 if kind=='fm' else 0),128),nn.SiLU(),
                   nn.Linear(128,128),nn.SiLU(),nn.Linear(128,2 if kind=='fm' else 4))
            opt=torch.optim.AdamW(net.parameters(),lr=.001)
            rng=torch.Generator().manual_seed(s+1)
            losses=[]
            for _ in range(2000):
                idx=torch.randint(500,(64,),generator=rng)
                a,b=x[idx],y[idx]
                if kind=='fm':
                    noise=torch.randn_like(b)
                    t=torch.rand(64,1)
                    v=net(torch.cat((a,noise*(1-t)+b*t,t),1))
                    loss=(v-(b-noise)).square().mean()
                else:
                    mu,ls=net(a).chunk(2,-1)
                    ls=ls.clamp(-3,1)
                    loss=(ls+.5*((b-mu)*torch.exp(-ls)).square()).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                losses.append(loss.item())
            assert np.isfinite(losses).all()
            params={f'a{i}':v.detach().numpy() for i,v in enumerate(net.parameters())}
            write(path,seconds=time.perf_counter()-start,loss=losses,**params)
            note(s,kind,'fit',time.perf_counter()-start)
@lru_cache(None)
def weights(kind,seed):
    with np.load(W/f'net-{kind}-{seed}.npz') as d:return [d[f'a{i}'] for i in range(6)]
def predict(method,seed,hist,k,initial,noise):
    assert not hist[k:].any()
    w=weights('fm' if method=='fm' else 'gaussian',seed)
    def mlp(x):
        for i in (0,2):
            x=w[i]@x+w[i+1]
            x=x/(1+np.exp(-np.clip(x,-60,60)))
        return w[4]@x+w[5]
    if method=='fm':
        z=noise.copy()
        for i in range(16):
            z+=mlp(np.r_[hist.ravel(),z,i/16].astype(np.float32))/16
        return z
    u=mlp(hist.ravel())
    return u[:2] if method=='mean' else u[:2]+noise*np.exp(np.clip(u[2:],-3,1))
if __name__=='__main__':fit()
