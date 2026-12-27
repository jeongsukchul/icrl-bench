"""Decision probes on public prefixes. Only the scoring function reads targets."""
from itertools import product
from pathlib import Path
import hashlib
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.spatial import cKDTree
from scipy.stats import qmc
from common import ROOT, write, note

BASE=ROOT.parent
NAV=BASE/'nav_sets_1217/out'
ALC=BASE/'alchemy_p9_1216'
DARK=BASE/'dark_transfer_1217/reports/codes_42.npz'
OUT=ROOT/'raw/E42-42.npz'
METHODS=('Full','Gaussian','KNN16','Draw1','Draw16')
R=.105
SHIFT=np.array([0,.06,.12,-.06,-.12])
DIR=np.c_[np.cos(np.arange(8)*np.pi/4),np.sin(np.arange(8)*np.pi/4)]
GRID=np.array([np.vstack([np.zeros((1,2))]+[r*DIR for r in radii])
               for radii in ((.31,.535,.76),(.35,.57,.79))])
assert min(cKDTree(g).query(g,k=2)[0][:,1].min() for g in GRID)>2*R


def knn(x,y,fold):
    pred=np.empty_like(y)
    near=np.empty(len(x),int)
    distance=np.empty(len(x))
    for test in (fold,~fold):
        train=np.flatnonzero(~test)
        scale=x[train].std(0).clip(1.e-10)
        dist,idx=cKDTree(x[train]/scale).query(x[test]/scale,k=16)
        w=1/np.maximum(dist,1.e-10)
        w/=w.sum(1,keepdims=True)
        pred[test]=np.einsum('ij,ij...->i...',w,y[train[idx]])
        near[test]=train[idx[:,0]]
        distance[test]=dist[:,0]
    return pred,near,distance


def dark():
    g=np.load(DARK)['goals'].astype(float)
    assert g.shape==(320,4,2) and np.all(abs(g)==abs(g[:,:1])) and np.all(g!=0)
    s=np.sign(g)
    feat=np.concatenate([s,s.prod(-1,keepdims=True)],-1)
    p=np.array(list(product([0.,1.],repeat=4)))[1:]
    p/=p.sum(-1,keepdims=True)
    mu=p@feat
    rec=(1+mu@feat.transpose(0,2,1))/4
    err=np.abs(rec-p).max((1,2))
    # Canonicalize corners so no map-specific indexing enters the classifier.
    y=(1+mu@np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]).T)/4
    y=y.reshape(-1,4)
    pred,_,_=knn(mu.reshape(-1,3),y,np.arange(len(y))<len(y)//2)
    regret=y.max(-1)-y[np.arange(len(y)),pred.argmax(-1)]
    return dict(dark_error=err,dark_regret=regret.reshape(320,15))


def alchemy():
    d=dict(np.load(ALC/'control.npz'))
    mask,r,t,h=d['mask'],d['r'],d['t'],d['physics'].astype(float)
    n=mask.sum(1)
    p=mask/n[:,None]
    phi=np.c_[np.ones(len(h)),h,(h[:,:,None]*h[:,None,:]).reshape(len(h),-1)]
    features=[phi[:,:10],phi]
    def value(prob):
        one,two=[],[]
        for x in range(3):
            immediate=prob@r[:,x]
            one.append(immediate.max(-1))
            for y in range(3):
                # Unnormalized joint future values, one action per public outcome.
                mat=(t[:,x,:,None,None]==np.arange(8)[:,None])*r[:,None,None,y,:]
                z=(prob@mat.reshape(48,-1)).reshape(len(prob),6,8,6)
                two.append((immediate+z.max(-1).sum(-1)).max(-1))
        return np.stack([np.mean(one,0),np.mean(two,0)],axis=1)
    exact=value(p)
    stats=[]
    groups=[]
    for f in features:
        # Different rational moments with denominators <=48 differ by at least 1/48².
        _,ids=np.unique(np.round(p@f,10),axis=0,return_inverse=True)
        ids=ids.ravel()
        merged=np.zeros((ids.max()+1,48))
        np.add.at(merged,ids,p)
        grouped=value(merged/np.bincount(ids)[:,None])[ids]
        groups.append(ids)
        stats.append(grouped)
    with np.load(ALC/'out/42/results.npz') as z:
        assert z['eval_seed']==2026121665 and z['stages'][3]=='ppo200' and z['methods'][2]=='fm'
        a,o,b=[z[k][2,3,:,4] for k in ('action','outcome','before')]
        idx=np.broadcast_to(d['init'][4],a.shape[:-1])
        seen=[]
        for j in range(10):
            x=z['axes'][:,:,j,None]
            assert np.array_equal(n[idx],b[...,j])
            np.testing.assert_array_equal(t[np.arange(48),x,a[...,j]],o[...,j])
            seen.append(idx)
            idx=d['nxt'][idx,x,a[...,j],o[...,j]]
            assert idx.min()>=0
    ranks=[np.linalg.matrix_rank(f) for f in features+[np.c_[phi,r.reshape(48,-1)]]]
    return dict(alc_groups=np.array(groups),alc_values=np.array([exact,*stats]),
                alc_ranks=np.array(ranks),alc_seen=np.stack(seen,-1))


def read_nav(level):
    with np.load(NAV/f'paired_m{level}_s42.npz') as z:
        assert list(z['methods'][[2,4]])==['gmm16','fm_plus'] and z['rules'][3]=='set'
        assert list(z['splits'])==['ID','OOD06','OOD12','In06','In12']
        np.testing.assert_array_equal(z['eval_seeds'],np.arange(101,109))
        hit=z['episode_return'][:,[2,4],3,:,:8]
        act=z['action'][:,[2,4],3,:,:8].astype(float)
        truth=z['truth'].astype(float)
        cue=z['cue']
        assert np.array_equal(hit,np.linalg.norm(act-truth[:,None,:,None],axis=-1)<R)
        np.testing.assert_allclose(truth,truth[0]+SHIFT[:,None,None]*DIR[z['sector']],atol=1.e-7)
    # Deduplicate only by visible attributes. Keep every test event when scoring.
    ids=np.argwhere(np.concatenate([np.zeros_like(hit[...,:1]),hit.cumsum(-1)[...,1::2]],-1)==0)
    shift,source,world,k=ids.T
    actions=act[shift,source,world].copy()
    actions[np.arange(8)>=k[:,None]*2]=0
    obs=np.c_[cue[world],2*k,actions.reshape(len(k),-1)]
    unique,inv=np.unique(obs,axis=0,return_inverse=True)
    return ids,unique,inv.ravel(),truth


def integrate(obs,seed):
    # Same scrambled local coordinates in every sector and shift. No test labels.
    sample=qmc.Sobol(2,scramble=True,seed=seed).random_base2(9)
    lo=ndtr([-2.,-3.])
    u,b=(ndtri(lo+sample*(1-2*lo))*[.085,.016]).T
    radius=.52+.20*(u/.17)**2+b
    xy=(DIR[:,None,None,:]*(radius+SHIFT[:,None])[...,None]
        +DIR[:,None,None,::-1]*[-1,1]*u[:,None]).reshape(8,-1,2)
    moments=np.zeros((len(obs),5))
    disks=np.zeros((len(obs),2,25))
    mass=np.zeros(len(obs),int)
    for cue in np.unique(obs[:,:3],axis=0):
        rows=np.flatnonzero((obs[:,:3]==cue).all(1))
        bits=np.where(np.arange(8)[:,None]&[1,2,4],1,-1)
        keep=((cue==0)|(cue==bits)).all(1)
        points=xy[keep].reshape(-1,2)
        x,y=points.T
        features=np.c_[x,y,x*x,x*y,y*y]
        # Binary membership of each quadrature point in both action grids.
        cols=np.hstack([np.linalg.norm(points[:,None]-g,axis=-1)<R for g in GRID])
        assert cols.reshape(len(x),2,25).sum(-1).max()<=1
        # Group the point indices for each disk once per cue.
        groups=[np.flatnonzero(col) for col in cols.T]
        # Sort by past length so padded zeros never participate.
        for k in range(0,9,2):
            eligible=rows[obs[rows,3]==k]
            for j in range(0,len(eligible),96):
                ix=eligible[j:j+96]
                alive=np.ones((len(ix),len(x)),bool)
                for step in range(k):
                    a=obs[ix,4+2*step:6+2*step]
                    alive &= (x-a[:,0,None])**2+(y-a[:,1,None])**2>=R*R
                mass[ix]=alive.sum(1)
                weights=alive.astype(float)
                # An empty quadrature support invalidates the decision gate.
                if (mass[ix]==0).any():
                    weights[mass[ix]==0]=1.
                denom=weights.sum(1,keepdims=True)
                moments[ix]=(weights@features)/denom
                hit=np.stack([weights[:,g].sum(1) for g in groups],axis=1)
                disks[ix]=(hit/denom).reshape(-1,2,25)
    x,y=moments[:,:2].T
    moments[:,2:]-=np.c_[x*x,x*y,y*y]
    return moments,disks,mass


def gaussian(m,order=48):
    # Standard normal marginal integrated in x. Clamp to 10 std and
    # use a sine substitution to resolve the circular endpoints.
    nodes,w=np.polynomial.legendre.leggauss(order)
    t=np.pi*nodes/2
    w*=np.pi*np.cos(t)/2/np.sqrt(2*np.pi)
    cx,cy=GRID.reshape(-1,2).T[:,:,None]
    out=[]
    for i in range(0,len(m),192):
        mx,my,vx,c,vy=m[i:i+192].T[:,:,None,None]
        sx=np.sqrt(vx.clip(1.e-14))
        slope=c/sx
        sy=np.sqrt((vy-slope**2).clip(1.e-14))
        l=((cx-R-mx)/sx).clip(-10,10)
        h=((cx+R-mx)/sx).clip(-10,10)
        a=(h-l)/2
        z=(l+h)/2+a*np.sin(t)
        dy=np.sqrt((R*R-(mx+sx*z-cx)**2).clip(0))
        delta=cy-my-slope*z
        cond=ndtr((delta+dy)/sy)-ndtr((delta-dy)/sy)
        out.append((a*cond*np.exp(-.5*z*z)*w).sum(-1))
    return np.vstack(out).reshape(len(m),2,25)


def choose(q,mass,ids,inv,mom,level):
    shift,source,world,k=ids.T
    rng=np.random.default_rng(4200+level)
    g=gaussian(mom)
    check=np.max(abs(gaussian(mom[::31],96)-g[::31]))
    actual=q[inv]
    proxy=np.zeros_like(actual)
    near=np.empty(len(inv),int)
    distance=np.empty(len(inv))
    for b in range(2):
        rows=np.flatnonzero(source==b)
        proxy[rows],n,d=knn(mom[inv[rows]],actual[rows],world[rows]<512)
        near[rows],distance[rows]=rows[n],d
    assert np.all((world[near]<512)!=(world<512))
    estimates=[actual,g[inv],proxy]
    orders=[np.argsort(-v,axis=-1,kind='stable')[...,:2] for v in estimates]
    # IID categorical samples of disk membership (the complement is category 25).
    u=rng.random((len(q),2,16))
    label=(u[...,None]>=q.cumsum(-1)[:,:,None,:]).sum(-1)
    tie=rng.random(q.shape)
    for count in (1,16):
        freq=(label[:,:,:count,None]==np.arange(25)).sum(-2)
        orders.append(np.argsort(-(freq+tie),axis=-1)[...,:2][inv])
    choices=np.stack(orders,axis=2)
    probs=np.take_along_axis(actual[:,:,None],choices,axis=-1)
    expected=probs[...,0]+.5*probs[...,1]
    assert np.all(expected<=expected[:,:,:1]+1.e-12)
    cross=orders[0][near,:,0]
    regret=probs[:,:,0,0]-np.take_along_axis(actual,cross[...,None],axis=-1)[...,0]
    return dict(ids=ids,inv=inv,mom=mom,mass=mass,q=q,gauss=g,proxy=proxy,draw=label,
                choices=choices,expected=expected,near=near,distance=distance,regret=regret,gauss_error=check)


def collect():
    assert not OUT.exists()
    result={**alchemy(),**dark(), 'grid':GRID,'methods':np.array(METHODS)}
    files=[ALC/'control.npz',ALC/'out/42/results.npz',DARK]
    for level in (2,4,8):
        files.append(NAV/f'paired_m{level}_s42.npz')
        ids,obs,inv,truth=read_nav(level)
        shift,source,world,k=ids.T
        if level>2: np.testing.assert_array_equal(result['truth'],truth)
        result['truth']=truth
        result[f'obs{level}']=obs
        for seed in (421,422):
            note('integrate',level,seed,len(obs))
            mom,q,mass=integrate(obs,seed)
            data=choose(q,mass,ids,inv,mom,level)
            centers=GRID[np.arange(2)[None,:,None,None],data['choices']]
            hit=np.linalg.norm(centers-truth[shift,world,None,None,None,:],axis=-1)<R
            assert not (hit.sum(-1)>1).any()
            data.update(hit=hit,reward=hit[...,0]+.5*hit[...,1])
            result.update({f'L{level}_{seed}_{key}':arr for key,arr in data.items()})
            note(level,seed,'eligible',int((k>0).sum()),'min mass',int(mass.min()))
    result['inputs']=np.array([str(f.relative_to(BASE)) for f in files])
    result['sha256']=np.array([hashlib.sha256(f.read_bytes()).hexdigest() for f in files])
    write(OUT,**result)


if __name__=='__main__':
    collect()
