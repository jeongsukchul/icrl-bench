"""Recalculate every statistic from frozen E44 arrays. Cases with fixed candidate tables are separate."""
import numpy as np
from common import ROOT,write
from scipy.spatial import cKDTree
from scipy.special import expit
D=ROOT/'raw'
SPEED=('ant','hopper','walker2d','humanoid','halfcheetah','swimmer')
CONT=('Goal','Full','Raw','Car','darkpoint','XLand','Push')+SPEED[:-1]
SEED=2026122444
def get(task,s):
    with np.load(D/f'E44-{task}-{s}.npz') as f:return dict(f)
def rms(x,axis=-1):return np.sqrt(np.mean(x*x,axis=axis))
def sd(x):return rms(x.astype(float).std(-2))
def stats(x):
    return dict(mean=float(np.mean(x)),maximum=float(np.max(x)),minimum=float(np.min(x)))
def rank(z):
    k,d=z.shape[-2:]
    sv=np.linalg.svd(np.concatenate([z,np.ones((*z.shape[:-1],1))],-1),compute_uv=False)
    return (sv>1.e-6).sum(-1),sv[...,-1]
def qtv(p,y):
    return abs(p-y).sum(-1)/2
def split_rows(out,task,s,m,metrics,groups):
    for name,idx in groups:
        if np.any(idx):
            out.append(dict(task=task,seed=s,method=m,group=name,n=int(np.sum(idx)),
                       **{k:float(np.mean(v[idx])) for k,v in metrics.items()}))

def finite(task,s,base=None):
    rg=np.random.default_rng([SEED,8,s])
    a=get('Grid'+task if task in SPEED else task,s)
    z=a['z'].astype(float)
    p=a['p']
    ranks,sv=rank(z)
    out=[]
    if task=='Corners':
        n=len(z)
        p=np.tile(p,(n,1))
        labels=np.repeat(np.arange(n)//32%2,15)
        zz=np.repeat(z,15,axis=0)
        actions=np.repeat(a['oracle'],15,axis=0)
        meanact=a['mean_a'].reshape(len(p),-1)
        tables=np.tile(a['p'][None],(n,1,1))@z
        gaps=np.array([cKDTree(v).query(v,2)[0][:,1].min() for v in tables])
    else:
        zz=np.broadcast_to(z,(len(p),*z.shape))
        if task=='Alchemy':
            masks=a['allm']
            probs=masks/masks.sum(-1,keepdims=True)
            np.testing.assert_allclose(probs[a['idx']],p)
            actions=np.broadcast_to(a['oracle'].argmax(-1).T,(len(p),len(z),3))
            meanact=a['mean_a'].argmax(-1).T
        elif task.startswith('Room'):
            from e40_data import posterior
            np.testing.assert_allclose(posterior(a['test'],a['rule']),p)
            probs=np.unique(p.round(12),axis=0)
            actions=(a['oracle']>0)[...,None]
            meanact=a['mean_a']>0
        else:
            masks=np.array([((np.arange(8)>=i)&(np.arange(8)<=j)) for i in range(8) for j in range(i,8)])
            probs=masks/masks.sum(1,keepdims=True)
            actions=a['oracle']
            meanact=a['mean_a'][:,0]
            if task!='swimmer':
                for key in ('fm','fm_a','gaussian','gaussian_a'):
                    v=base[key]
                    a[key]=v.reshape(len(p),*v.shape[-2:])
        tables=probs@z
        gaps=cKDTree(tables).query(tables,2)[0][:,1]
    np.testing.assert_allclose(p.sum(-1),1)
    n,k=p.shape
    count=(p>0).sum(1)
    allrows=np.ones(n,bool)
    multi=count>=2
    groups=[('All',allrows),('Multi',multi)]+[(f'S{i}',count==i) for i in np.unique(count)]
    if task=='Corners':groups+=[('ID',multi&(labels==0)),('OOD',multi&(labels==1))]
    if task.startswith('Room'):groups+=[('ID',np.arange(n)<384),('OOD',np.arange(n)>=384)]
    if task in SPEED and task!='swimmer':groups+=[('T'+str(i),np.arange(n)%3==i) for i in range(3)]
    mu=np.einsum('ni,nij->nj',p,zz)
    if task=='Alchemy' or task.startswith('Room'):
        # Probability of a different modal action under two independent true draws.
        nc=6 if task=='Alchemy' else 2
        probs_a=np.einsum('nk,nkac->nac',p,np.eye(nc)[actions.astype(int)])
        response=np.maximum(0.,1-(probs_a**2).sum(-1)).mean(-1)
        avgdiff=((actions!=meanact[:,None]).mean(-1)*p).sum(-1)
    else:
        center=(actions*p[...,None]).sum(1)
        response=np.sqrt(((actions-center[:,None])**2*p[...,None]).sum(1).mean(-1))
        avgdiff=rms(center-meanact)
    reference=dict(count=count,effective=1/(p**2).sum(-1),response=response,mean_mismatch=avgdiff)
    dref=sd(zz)
    shape=dict(rank_min=int(np.min(ranks)),rank_max=int(np.max(ranks)),svmin=float(np.min(sv)),dim=z.shape[-1],k=k,
               groups=int(tables.shape[-2]),unique=int(tables.shape[-2] if task=='Corners' else len(np.unique(tables.round(8),axis=0))),
               gap=float(gaps.min()),n=n,multi=int(multi.sum()),spread=float(dref.mean()))
    if task=='swimmer':
        split_rows(out,task,s,'Exact',reference,groups)
        return out,shape
    size=a['fm'].shape[1]
    u=rg.random((n,size))
    true_ix=(u[...,None]>=p.cumsum(-1)[:,None,:]).sum(-1).clip(0,k-1)
    truth=zz[np.arange(n)[:,None],true_ix]
    def classify_mean(estimate):
        if task=='Corners':
            dist=((estimate.reshape(-1,15,1,z.shape[-1])-tables[:,None])**2).sum(-1)
            pred=a['p'][dist.argmin(-1)].reshape(n,k)
        else:
            idx=cKDTree(tables).query(estimate)[1]
            pred=probs[idx]
        return qtv(pred,p)
    for method,y in [('Exact',truth),('FM',a['fm']),('Gaussian',a['gaussian'])]:
        prob=np.zeros_like(p)
        score=np.empty(n)
        near=np.zeros(n)
        for start in range(0,n,64):
            sl=slice(start,start+64)
            v=y[sl].astype(float)
            ref=zz[sl]
            dist=((v*v).sum(-1)[...,None]+(ref*ref).sum(-1)[:,None]-2*(v@ref.transpose(0,2,1))).clip(0)
            score[sl]=(np.sqrt(dist/z.shape[-1]).mean(1)*p[sl]).sum(-1)-.5*rms(v[:,::2]-v[:,1::2]).mean(1)
            ix=dist.argmin(-1)
            np.add.at(prob[sl],(np.arange(len(v))[:,None],ix),1/size)
            near[sl]=np.sqrt(np.where(p[sl,None]>0,dist,np.inf).min(-1)/z.shape[-1]).mean(-1)
        np.testing.assert_allclose(prob.sum(1),1)
        delta=classify_mean(y.mean(1))
        if method=='Exact':
            np.testing.assert_allclose(qtv(prob,p),qtv(np.eye(k)[true_ix].mean(1),p))
            assert near.max()<1e-6
        vals=dict(reference,energy=score,tv=qtv(prob,p),invalid=(prob*(p==0)).sum(-1),distance=near,
                  mean_error=rms(y.mean(1)-mu),mean_failure=delta>1e-7,
                  mean_tv=delta,spread=sd(y))
        if method!='Exact':
            act=a[method.lower()+'_a']
            if task.startswith('Room'):
                pr=(act>0).mean(1)
                vals['pred_response']=2*pr*(1-pr)
            elif task=='Alchemy':
                counts=np.eye(6)[act.argmax(-1)].mean(1)
                vals['pred_response']=1-(counts**2).sum(-1)
            else:vals['pred_response']=sd(act)
        split_rows(out,task,s,method,vals,groups)
        if task=='Corners':
            # Resample maps with all their masks retained, holding the trained estimator fixed.
            v=vals['tv'].reshape(-1,15)[:,multi[:15]].mean(1)
            if method=='Exact':
                ref_tv=v
                indices=rg.integers(len(v),size=(2000,len(v)))
            else:
                shape[method+'_interval']=np.quantile((v-ref_tv)[indices].mean(1),[.025,.975]).tolist()
    return out,shape

def energy(y,t):
    # Paired independent copies rather than an N² distance matrix.
    return rms(y-t[...,None,:]).mean(-1)-.5*rms(y[...,::2,:]-y[...,1::2,:]).mean(-1)
def continuous(task,s,a):
    rows=[]
    for split in (['ID','OOD'] if task=='Push' else ['Test']):
        d=a if task!='Push' else {k[len(split)+1:]:v for k,v in a.items() if k.startswith(split+'_')}
        t=d['true'][:,None]
        for m in ('fm','gaussian'):
            y=d[m]
            assert y.shape[:3]==(len(t),3,64)
            score=energy(y,t)
            sp=sd(y)
            error=rms(y.mean(-2)-t)
            for pos,i in [('All',slice(None)),('T0',0),('T1',1),('T2',2)]:
                item=dict(task=task,seed=s,method=m.title() if m!='fm' else 'FM',group=split+pos,n=len(t),
                          energy=float(score[:,i].mean()),spread=float(sp[:,i].mean()),mean_error=float(error[:,i].mean()))
                if task=='XLand':
                    if pos=='T0':
                        pr=np.eye(6)[d[m+'_a'].argmax(-1)].mean(1)
                        item.update(pred_response=float((1-(pr**2).sum(1)).mean()),swap=float((d['oracle'].argmax(-1)!=d['swap'].argmax(-1)).mean()))
                else:
                    item['pred_response']=float(sd(d[m+'_a'])[:,i].mean())
                    if 'swap' in d:item['swap']=float(rms(d['oracle']-d['swap'])[:,i].mean())
                rows.append(item)
    return rows

def nav(s):
    d=get('Nav',s)
    out=[]
    dirs=np.arange(8)*np.pi/4
    axes=np.c_[np.cos(dirs),np.sin(dirs)]
    for level,p,goals,y,act in zip((2,4,8),d['p'],d['true'],d['y'],d['a']):
        rng=np.random.default_rng([SEED,level,s])
        exact=(rng.random((len(p),16,1))>=p.cumsum(-1)[:,None]).sum(-1).clip(0,7)
        for m,ix in [('Exact',-1),('Gaussian',0),('FM',1),('FMplus',2)]:
            label=exact if ix==-1 else (y[ix]@axes.T).argmax(-1)
            q=np.eye(8)[label].mean(1)
            for i,sp in enumerate(['ID','Out06','Out12','In06','In12']):
                row=dict(task='Nav',seed=s,method=m,group=sp+'M'+str(level),n=len(p),tv=float(qtv(p,q).mean()),
                         invalid=float((q*(p==0)).sum(1).mean()))
                if ix>=0:
                    row.update(energy=float(energy(y[ix],goals[i]).mean()),spread=float(sd(y[ix]).mean()),
                               action_diff=float(rms(act[ix]-act[0]).mean()))
                out.append(row)
    return out

def compute():
    rows=[]
    geometry={}
    for task in ('Corners','Alchemy','RoomZ','RoomRaw',*CONT,'swimmer','Nav'):
        for s in range(42,48 if task=='Nav' else 47 if task=='Goal' else 45):
            if not (D/f'E44-{task}-{s}.npz').exists() and task!='swimmer':
                raise FileNotFoundError((task,s))
            if task=='Nav':
                rows+=nav(s)
                continue
            base=None
            if task in CONT:
                base=get(task,s)
                rows+=continuous(task,s,base)
                if task not in SPEED: continue
                assert (D/f'E44-Grid{task}-{s}.npz').exists()
            result,shape=finite(task,s,base)
            rows+=result
            geometry[f'{task}_{s}']=shape
    assert all(np.isfinite(v) for r in rows for v in r.values() if isinstance(v,float))
    write(ROOT/'reports/E44/metrics.json',rows=rows,geometry=geometry)

if __name__=='__main__':compute()
