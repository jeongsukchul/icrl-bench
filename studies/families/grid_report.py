"""E53 and E54. Validate realized actions and feedback prior to publication."""
import sys,time
from functools import lru_cache
from itertools import product
import numpy as np
from common import ROOT,SPLITS
from reuse_spec import SEEDS,sha
from shape_publish import package,report
from results import curves,csvout
import e53_specs as X
import e54_specs as D
eq=np.testing.assert_array_equal
def names(e):return tuple(m for group in X.ARMS.values() for m in group) if e=='E53' else D.ARMS
def spec(e):return X if e=='E53' else D
def paths(e,s,case,sp):
    return [X.path(s,a,sp,case) for a in X.ARMS] if e=='E53' else [D.path(s,sp,case)]

def first_hit(r):
    n,k=r.shape
    return np.where((r>0).any(1),(r>0).argmax(1),k)

def xcheck(s,a,sp,case):
    n,k,h=X.N,X.K,X.H
    with np.load(X.path(s,a,sp,case)) as f:
        eq(X.hashes(s,a,sp),f['hashes'])
        eq(f['methods'],X.ARMS[a])
        assert int(f['seed'])==s and f['split']==sp and f['case']==case and f['eval_seed']==X.ES
        assert bool(f['audit'])==(s==42 and sp=='ID' and a in ('fm','gaussian'))
        z,pick,cmd,replay,blen,v=[f[t] for t in ('z','pick','cmd','replay','length','var')]
        r=f['reward'].sum(-1).astype(float)
        length=blen.sum(-1)
        live=blen>0
        assert r.shape==(len(X.ARMS[a]),n,k) and (length>0).all() and (length<=h).all()
        eq(blen,np.clip(length[:,:,:,None]-81*np.arange(3),0,81))
        eq(cmd>=0,np.arange(81)<blen[...,None])
        assert (cmd<6).all() and np.isfinite(z).all() and np.isfinite(v).all()
        np.testing.assert_allclose(r,(r>0)*(1-.9*length/h),atol=2e-6)
        assert (length[r==0]==h).all()
        ix=np.arange(n)
        first=first_hit(r[0])
        col=first.clip(max=k-1)
        old=np.arange(k)>first[:,None]
        size=length[0,ix,col][:,None]
        cover=old[:,:,None] & (np.arange(3)*81<size[:,:,None])
        for m,label in enumerate(X.ARMS[a]):
            for obj in (r,cmd,z,length):eq(obj[m][~old],obj[0][~old])
            keyidx=np.arange(60).reshape(k,3)
            alt=first[:,None,None]*3+np.arange(3) if label.endswith('Hold') else 60+np.arange(3)
            eq(pick[m],np.where(cover & label.endswith(('Hold','Random')),alt,keyidx))
            if label.endswith('Z'):
                ref=z[0,ix,col][:,None]
                eq(z[m][cover],np.broadcast_to(ref,z[m].shape)[cover])
            count=np.where(old & label.endswith('Replay'),np.minimum(length[m],size),0)
            eq(replay[m].sum(-1),count)
            if label.endswith('Replay'):
                take=np.arange(h)<count[...,None]
                tape=cmd[0,ix,col].reshape(n,1,h)
                eq(cmd[m].reshape(n,k,h)[take],np.broadcast_to(tape,(n,k,h))[take])
                if case=='Fixed':
                    assert (r[m][old]>0).all()
                    eq(length[m][old],np.broadcast_to(size,old.shape)[old])
        with np.load(X.SRC/(sp+'.npz')) as q:eq(f['ids'],q['ids'])
        if case=='Fixed':
            eq(f['keys'][:,:,0],np.broadcast_to(f['keys'][:,:1,0],(n,k,2)))
            with np.load(X.path(s,a,sp,'Fresh')) as fr:
                eq(f['keys'][:,:,1],fr['keys'][:,:,1])
                eq(f['keys'][:,0],fr['keys'][:,0])
                eq(f['noise'],fr['noise'])
                eq(cmd[:,:,0],fr['cmd'][:,:,0])
        return r,length,f['keys'],f['noise'],(v*live).sum(-1)/live.sum(-1)

def darkcheck(s,sp,case):
    d,h,n=D.CASES[case]
    k=D.K
    train,test=D.grids(d)
    with np.load(D.path(s,sp,case)) as f:
        eq(f['hashes'],D.hashes(s,case))
        eq(f['methods'],D.ARMS)
        assert f['seed']==s and f['split']==sp and f['case']==case and f['eval_seed']==D.ES
        eq(f['goals'],test)
        r,when,y,u,z,start,table=[f[q] for q in ('reward','when','success','commands','targets','starts','table')]
        eq(r>0,y)
        rng=np.random.default_rng([D.ES,d])
        eq(rng.standard_normal((k+1,n,2)).astype('f'),f['eps'])
        rng.random((k,n,d*d))
        eq(start,rng.integers(d,size=(k,n,2)) if sp=='OOD' else np.zeros_like(start))
        assert r.shape==(len(D.ARMS),n,k) and (u<5).all()
        assert (z>=0).all() and (z<d).all() and f['losses'].shape==(2000,3) and np.isfinite(f['losses']).all()
        movement=np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])
        visited=np.zeros((len(D.ARMS),n,d*d),bool)
        observed=f['visited']
        for t in range(k):
            pos=np.broadcast_to(start[t],(len(D.ARMS),n,2)).copy()
            seen=visited[np.arange(len(D.ARMS))[:,None],np.arange(n),z[:,:,t,0]*d+z[:,:,t,1]]
            eq(seen,observed[:,:,t])
            # Check the original simulator using an independent bounded walk.
            allpos=np.empty((*pos.shape[:2],h,2),int)
            for step in range(h):
                pos=(pos+movement[u[:,:,t,step]]).clip(0,d-1)
                allpos[:,:,step]=pos
            visited[np.arange(len(D.ARMS))[:,None,None],np.arange(n)[None,:,None],allpos[...,0]*d+allpos[...,1]]=True
            hit=(allpos==test[:,None,:]).all(-1)
            eq(hit.sum(-1),r[:,:,t])
            eq(np.where(hit.any(-1),hit.argmax(-1)+1,h+1),when[:,:,t])
            delta=z[:,:,t,None,:]-np.concatenate((np.broadcast_to(start[t,:,None],(len(D.ARMS),n,1,2)),allpos[:,:,:-1]),2)+d-1
            expect=table[delta[...,0],delta[...,1]]
            for i in (4,10):
                prior=y[i,:,:t].any(-1)
                if prior.any():expect[i,prior]=u[i-4,prior,y[i-4,prior].argmax(-1)]
            eq(u[:,:,t],expect)
        for b,w in [(0,6),(6,6),(12,2)]:
            first=first_hit(r[b])
            old=np.arange(k)>first[:,None]
            for i in range(b,b+w):
                for x in (r,u,z):eq(x[i][~old],x[b][~old])
                if D.ARMS[i].endswith('Z'):
                    ref=z[b,np.arange(n),first.clip(max=k-1)]
                    eq(z[i][old],np.broadcast_to(ref[:,None],z[i].shape)[old])
        for i in (5,11,13,14,15):
            past=(y[i].cumsum(-1)-y[i])>0 if i!=15 else np.ones_like(y[i])
            eq(z[i][past],np.broadcast_to(test[:,None],z[i].shape)[past])
        return r.astype(float),when,start,f['losses'],float(f['accuracy']),z,observed

@lru_cache(None)
def load_grid(e,s,case,sp):
    if e=='E54':return darkcheck(s,sp,case)
    group=[xcheck(s,a,sp,case) for a in X.ARMS]
    for row in group[1:]:
        for j in [2,3]:eq(row[j],group[0][j])
    return tuple(np.concatenate([r[i] for r in group]) if i in (0,1,4) else group[0][i] for i in range(5))

def metrics(r):
    y=r>0
    v=curves({'return':r,'success':100.*y,'discovered':100.*(y.cumsum(1)>0)})
    v['cumulative_success']=v['success'].cumsum()/100
    return v

def jobgroup(e,s,case):
    mod=spec(e)
    grid=e=='E53'
    h,n=(X.H,X.N) if grid else D.CASES[case][1:]
    title='XLand reuse' if grid else 'Darkroom reuse'
    data=[load_grid(e,s,case,sp) for sp in SPLITS]
    if not grid:
        eq(data[0][3],data[1][3])
        losses=data[0][3].reshape(100,20,3).mean(1)
        trace=[dict(zip(['train/fm_mse','train/gaussian_nll','train/point_mse'],map(float,v)),**{'train/update':20*(i+1),'bc/train_accuracy':data[0][4]}) for i,v in enumerate(losses)]
        meta,_=package(e,title,case+'JointFit',case+'JointFit',s,trace,protocol=mod.PROTOCOL.stem)
        meta['job_type']='train'
        meta['config'].update(comparison_variable='success_reuse',training_budget='BC 1500, joint estimators 2000',updates=2000)
        yield meta,trace
    for i,label in enumerate(names(e)):
        rows=[{} for _ in range(mod.K)]
        for sp,dataset in zip(SPLITS,data):
            v=metrics(dataset[0][i])
            for t,row in enumerate(rows):
                row[sp+'/episode']=t+1
                row.update({sp+'/'+key:float(a[t]) for key,a in v.items()})
        ref=next((a for a in ('GaussianBase','Point','Direct') if label.startswith(a.replace('Base',''))),'FMBase')
        meta,_=package(e,title,case+ref,case+label,s,rows,protocol=mod.PROTOCOL.stem,eval_seed=mod.ES,K=mod.K,H=h,
                   trials_per_split=n,condition=case,retained_history=True,nfe=(32 if grid else 16) if label.startswith('FM') else 0)
        meta['job_type']='eval'
        meta['config'].update(comparison_variable='success_reuse',training_budget='frozen 30M' if grid else 'frozen E54 BC + estimator')
        yield meta,rows

def grid_jobs(e):
    for s,case in product(SEEDS,spec(e).CASES):yield from jobgroup(e,s,case)

if __name__=='__main__':
    from e40_stream import main
    e=sys.argv[1]
    todo=list(product(SEEDS,spec(e).CASES))
    end=time.monotonic()+7200
    while todo and time.monotonic()<end:
        for s,c in list(todo):
            if all(f.exists() for sp in SPLITS for f in paths(e,s,c,sp)):
                main(lambda:list(jobgroup(e,s,c)))
                todo.remove((s,c))
        if todo:time.sleep(6)
    assert not todo
