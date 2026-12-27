"""Offline inspection of frozen E89 models on the five held-out E91 traces."""
from push91 import *
import csv

def diagnose(s):
    x,y,z=[],[],[]
    for i in range(45,50):
        with np.load(modeldir(61,s)/f'data{i}.npz') as f:
            x.append(f['x']); y.append(f['y']); z.append(f['goal'])
    x,y,z=map(np.stack,(x,y,z))
    ep,t=np.indices((10,500))
    q=np.concatenate([x[...,:36],np.broadcast_to(np.stack([ep/10,t/500],-1),(5,10,500,2))],-1).astype('f')
    hist=np.concatenate([q,x[...,36:40],np.broadcast_to((t==499)[...,None],(5,10,500,1)),x[...,-1:]],-1).reshape(5,5000,44)
    ts=np.array([0,5,10,15,20,25,30,35,40,50,80,150,250,350,450,499])
    ix=(500*np.arange(10)[:,None]+ts).reshape(-1)
    obs=q.reshape(5,5000,38)[:,ix]
    z=np.broadcast_to(z[:,None,:],(5,len(ix),2))
    delta=obs[...,:3]-obs[...,4:7]+[.005,0,0]
    phase=np.where(np.linalg.norm(delta[...,:2],axis=-1)>.02,0,np.where(np.abs(delta[...,2])>.04,1,2))
    ref=y.reshape(5,5000,4)[:,ix]
    np.testing.assert_allclose(teacher(obs,z),ref,atol=.001)
    for b in ['DPT','ASTEROID','BC','Adapt']:
        if b in ['DPT','ASTEROID']:
            p=load_model(modeldir(89,s)/(b+'Full.msgpack'))
            policy=Agent(b,2,4,True,5000).policy
            @jax.jit
            def infer(mem,n,q):
                mask=j.broadcast_to(j.arange(5000)<n,mem.shape[:2])
                return policy.apply(p['policy'],mem,mask,q,j.zeros((5,0,1)))
            def predict(h):
                mem=encode(p['polmem'],h)
                return np.stack([np.asarray(infer(mem,int(i),obs[:,j])) for j,i in enumerate(ix)],1)
            a=predict(hist)
            blank=hist.copy(); blank[...,-1]=0
            no_r=predict(blank)
        else:
            a=act(actor(s,b),obs,z)
            no_r=a
        assert np.isfinite(a).all()
        for name,mask in [('approach',phase==0),('lower',phase==1),('push',phase==2),('push_early',(phase==2)&(ix<1000)),('push_late',(phase==2)&(ix>=4000))]:
            u,v=a[mask],ref[mask]
            dp=np.sum(u[:,:2]*v[:,:2],axis=-1)
            sel=np.linalg.norm(v[:,:2],axis=-1)>.1
            yield [s,b,name,len(u),np.mean((u-v)**2),np.mean((u[:,:2]-v[:,:2])**2),
                   np.mean((u[:,2]-v[:,2])**2),np.mean(u[:,2]),np.mean(v[:,2]),np.sum(sel),
                   np.mean(dp[sel]<0),np.mean(np.linalg.norm(u-no_r[mask],axis=-1))]
if __name__=='__main__':
    check()
    with (ROOT/'reports/cross_task_audit/push_phase.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['seed','model','phase','n','mse','xy_mse','z_mse','uz','target_uz','nontrivial_xy','opposite_xy_rate','reward_mask_delta'])
        for s in SEEDS:
            w.writerows(diagnose(s)); f.flush(); note(s,'done')
