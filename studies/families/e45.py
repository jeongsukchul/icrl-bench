"""Read-only teacher probes and matched two-hypothesis action errors."""
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr
from msgpack import unpackb
from flax.serialization import msgpack_restore
import json, hashlib
R=Path(__file__).resolve().parents[2]/'runs/track_a_1215'
B=R/'families_1218'
T=R/'dark_transfer_1217'
A=R/'alchemy_p9_1216'
D=B/'raw'
def weights(s):
    root=T/f'out/refit{s}'
    b=(root/'teacher.msgpack').read_bytes()
    assert hashlib.sha256(b).hexdigest()==json.loads((root/'teacher_done.json').read_text())['sha']
    return msgpack_restore(b)
def net(w,x,kind='actor'):
    for i in range(3):
        p=w[kind]['params'][f'Dense_{i}']
        x=x@p['kernel']+p['bias']
        if kind=='encoder' and i<2:x=np.expm1(np.minimum(x,0))+np.maximum(x,0)
        elif i<2 or kind!='cost_value':x=np.tanh(x)
    return x
def headings(o,angle):
    x=np.broadcast_to(o,(len(angle),*o.shape)).copy()
    co=np.cos(angle[:,None])
    si=np.sin(angle[:,None])
    x[...,3]=co
    x[...,4]=si
    x[...,6]=-si
    x[...,7]=co
    x[...,17]=.5*si
    x[...,18]=-.5*co
    return x
def rms(a,axis=-1):return np.sqrt(np.mean(a*a,axis))
def rho(a,b):return float(spearmanr(a.ravel(),b.ravel()).statistic)
def paired(pred,actions):
    # Swapping assignment changes the cost by the per-sample cost difference.
    err=np.square(pred[...,None,:]-actions[...,None,:,:]).mean(-1)
    n=err.shape[-2]
    diff=np.sort(err[...,0]-err[...,1],axis=-1)
    return err[...,1].mean(-1)+diff[...,:n//2].sum(-1)/n,err.min(-1).mean(-1)
def dark(s):
    w=weights(s)
    a=np.load(D/f'E44-Corners-{s}.npz')
    b=np.load(T/f'reports/codes_{s}.npz')
    z,o,ora=a['z'],a['public'],a['oracle']
    g=b['goals']
    ctx=np.concatenate([g[:,:,None],np.broadcast_to(b['hazards'][:,None],(len(g),4,8,2))],2).reshape(len(g),4,18)/1.5
    np.testing.assert_allclose(net(w,ctx,'encoder'),z,atol=1e-5)
    def forward(x):
        zz=np.broadcast_to(z,(*x.shape[:-1],4,32))
        return net(w,np.concatenate([np.broadcast_to(x[...,None,:],(*zz.shape[:-1],26)),zz],-1))
    np.testing.assert_allclose(forward(o),ora,atol=1e-5)
    # Check each heading-dependent slot using original observations.
    np.testing.assert_allclose(headings(o[:1],np.arctan2(o[:,4],o[:,3]))[:,0,[3,4,6,7,17,18]],o[:,[3,4,6,7,17,18]],atol=1e-5)
    xs=headings(o,np.arange(16)*np.pi/8)
    acts=forward(xs)
    sel=np.flatnonzero((a['p']>0).sum(1)==2)
    pairs=np.stack([np.flatnonzero(a['p'][i]) for i in sel])
    l,r=pairs.T
    def dist(y):return rms(y[:,l]-y[:,r])
    f=dict(d0=dist(ora),dz=dist(z),dg=dist(g),d16=rms(acts[:,:,l]-acts[:,:,r],(0,-1)))
    for method in ('fm','gaussian'):
        pred=a[method+'_a'].reshape(320,15,128,2)[:,sel]
        f[method],f[method+'_near']=paired(pred,ora[:,pairs])
    split=np.arange(320)//32%2
    f['split']=split
    f['norm']=np.zeros_like(f['dz'])
    f['strata']=np.zeros_like(f['dz'],int)
    for group in (0,1):
        idx=split==group
        f['norm'][idx]=dist(z[idx]/z[idx].std((0,1)).clip(.05))
        order=np.argsort(f['d0'][idx].ravel(),kind='stable').reshape(10,-1)
        ranks=np.empty(order.size,int)
        for k,row in enumerate(order):
            ranks[row[np.argsort(f['dz'][idx].ravel()[row],kind='stable')]]=k*2+np.arange(len(row))//(len(row)//2)
        f['strata'][idx]=ranks.reshape(-1,6)
    return f
def alchemy(s):
    q=np.load(A/'out/teacher.npz')
    true=np.load(A/'control.npz')['r'].argmax(-1)
    assert np.array_equal(true,q['pi'].argmax(-1))
    a=np.load(D/f'E44-Alchemy-{s}.npz')
    np.testing.assert_allclose(q['z'],a['z'])
    l,r=np.triu_indices(48,1)
    d=(true[l]!=true[r])
    assert np.all((~d).sum(0)==168) and d.any(1).all()
    z=q['z']
    ix=(a['p']>0).sum(1)==2
    p=a['p'][ix]
    l2,r2=np.nonzero(p)[1].reshape(-1,2).T
    out=dict(al_z=rms(z[l]-z[r]),al_d=d,al_pair_z=rms(z[l2]-z[r2]),al_same=true[l2,0]==true[r2,0])
    for method in ('fm','gaussian'):
        out['al_'+method]=abs(a[method+'_a'][ix].mean(1)-p@q['pi'][:,0]).sum(1)/2
    return out
def partial(x,y,*cov):
    a,b,*v=[rankdata(u).astype(float) for u in (x,y,*cov)]
    m=np.array([np.ones_like(a),*v]).T
    def res(t):return t-m@np.linalg.lstsq(m,t,rcond=None)[0]
    return float(np.corrcoef(res(a),res(b))[0,1])
def stats(f,group,method):
    idx=f['split']==group
    a,z,t,g,sc,e,w,n=[f[k][idx] for k in ('d0','dz','d16','dg','norm',method,'strata',method+'_near')]
    far=(w<10)&(w%2==1)
    close=(w<10)&~far
    assert far.sum()==close.sum()==240
    return dict(rho0=rho(z,a),rho16=rho(z,t),normalized=rho(sc,t),heading=rho(a,t),
                near=e[close].mean(),far=e[far].mean(),delta=e[far].mean()-e[close].mean(),
                nearest_delta=n[far].mean()-n[close].mean(),partial=partial(z,e,a,t,g),score=e.mean())
if __name__=='__main__':
    for s in range(42,45):
        file=D/f'E45-{s}.npz'
        f={**dark(s),**alchemy(s)}
        assert all(np.isfinite(v).all() for v in f.values())
        with file.open('xb') as out:np.savez_compressed(out,**f)
        print(s,stats(f,0,'fm'),stats(f,1,'fm'),f['al_same'].sum(),flush=True)
