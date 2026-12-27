"""Same-observation latent responsiveness on five held-out E61 recordings."""
from push91_eval import student_fn
from push91 import *


def diagnose(s):
    check()
    x,y,z = [],[],[]
    for i in range(45,50):
        with np.load(modeldir(61,s)/f'data{i}.npz') as d:
            x.append(d['x'])
            y.append(d['y'])
            z.append(d['goal'])
    x,y,z = map(np.stack,(x,y,z))
    ep,t = np.indices((10,500))
    q = np.concatenate([x[...,:36],np.broadcast_to(np.stack([ep/10,t/500],-1),
                              (5,10,500,2))],-1).astype('f')
    history = np.concatenate([q,x[...,36:40],np.broadcast_to((t==499)[...,None],(5,10,500,1)),
                               x[...,-1:]],-1).reshape(5,5000,44)
    apply,embed,_ = student_fn(s)
    mem = embed(history)
    # Sample approach, descent, push and late positions on the same trace.
    ts = np.array([0,5,10,15,20,25,30,35,40,50,80,150,250,350,450,499])
    ix = (500*np.arange(10)[:,None]+ts).reshape(-1)
    obs = q.reshape(5,5000,38)[:,ix]
    z0 = np.broadcast_to(z[:,None,:],(5,len(ix),2))
    z1 = np.roll(z0,1,axis=0)
    hand = obs[...,:3]
    delta = hand - obs[...,4:7] + [.005,0,0]
    phase = np.where(np.linalg.norm(delta[...,:2],axis=-1)>.02,0,
                     np.where(np.abs(delta[...,2])>.04,1,2))
    ref = teacher(obs,z0)
    np.testing.assert_allclose(ref[...,:2], y.reshape(5,5000,4)[:,ix,:2],atol=.001)
    def infer(codes):
        return np.stack([np.asarray(apply(mem,int(n),obs[:,i],codes[:,i]))
                         for i,n in enumerate(ix)],axis=1)
    res = {'FMStudent':np.stack([infer(z0),infer(z1)]),'Sawyer':np.stack([ref,teacher(obs,z1)])}
    for m in ('BC','Adapt'):
        p = actor(s,m)
        res[m] = np.stack([act(p,obs,z0),act(p,obs,z1)])
    assert all(np.isfinite(v).all() for v in res.values())
    write(ROOT/'raw'/f'E91-{s}-swap.npz',seed=s,phase=phase,ts=ix,z0=z0,z1=z1,
          protocol=digest(SPEC),**res)
    for m,(a,b) in res.items():
        note(s,m,'push response',np.linalg.norm((a-b)[phase==2],axis=-1).mean())


if __name__=='__main__':
    for s in SEEDS:
        diagnose(s)
