"""Transitions recorded in frame t reveal the previous endpoint, even across resets."""
from common import ROOT,write,note
from scipy.spatial import cKDTree
import numpy as np

ES=2026122433
D=ROOT/'models/E33'
SPLITS=('train0','train1','val','ID','OOD','archive')

def dist(x,layout):
    return np.linalg.norm(x[:,None]-layout[None,1:],axis=2).min(1)

def queries(f,first,layout,stream):
    # one row per question, consecutive rows have opposite correct answers
    out=[];xy=[];near=stream==5
    for pair in range(len(f)//2):
        a=2*pair
        xx=f[a:a+2,:,30:32]*1.5
        def candidates(side):
            x=f[a+side]
            t=np.arange(1,first[a+side,-1]+1)
            ep=np.searchsorted(first[a+side],t,side='left')-1
            t=t[(t-first[a+side,ep]>3)&(x[t,27]==0)]
            return t
        ta,tb=candidates(0),candidates(1)
        if near:
            coo=cKDTree(xx[0,ta]).sparse_distance_matrix(cKDTree(xx[1,tb]),.01,output_type='coo_matrix')
            ta,tb=ta[coo.row],tb[coo.col]
        else:
            np.testing.assert_array_equal(ta,tb)
            np.testing.assert_array_equal(xx[0],xx[1])
        x=(xx[0,ta]+xx[1,tb])*.5
        ca,cb=f[a,ta,28],f[a+1,tb,28]
        da,db=dist(x,layout[a]),dist(x,layout[a+1])
        sign=((ca==5)&(cb==0)&(da<=.18)&(db>=.22)).astype(int)-((ca==0)&(cb==5)&(da>=.22)&(db<=.18))
        ja=np.searchsorted(first[a],ta,side='left')-1
        jb=np.searchsorted(first[a+1],tb,side='left')-1
        for k in ([19] if near else range(1,20)):
            for lag in ([5] if near else ([1,5] if stream>=3 and k>=5 else [1])):
                good=(np.maximum(ja,jb)<=k-lag)&(ta<=first[a,k]-2)&(tb<=first[a+1,k]-2)
                choices=[np.where(good&(sign==y))[0] for y in (1,-1)]
                n=min(8,*map(len,choices))
                if not n:continue
                rng=np.random.default_rng([ES,stream,pair,k,lag])
                idx=np.stack([rng.choice(c,n,replace=False) for c in choices],1).ravel()
                no=np.zeros(len(idx),bool)
                if lag==5:
                    no=np.ones(len(idx),bool)
                    for side in range(2 if near else 1):
                        pts=xx[side,first[a+side,k-4]+1:first[a+side,k]+1]
                        no&=cKDTree(pts).query(x[idx])[0]>.20
                for ii,flag in zip(idx,no):
                    out.append([pair,k,ja[ii],jb[ii],ta[ii],tb[ii],sign[ii],lag,int(flag)])
                    xy.append(x[ii])
    return np.array(out,'i').reshape(-1,9),np.array(xy,'f').reshape(-1,2)

def scalars(f,st):
    # No positional features in this control.
    cost=f[:,:,28]
    r=np.arange(len(f))[:,None]
    def at(x):return x[r,st]
    t=np.arange(f.shape[1])
    hits=cost>0
    prev=np.concatenate([np.zeros_like(hits[:,:1]),hits[:,:-1]],1)
    return np.stack([np.log1p(at(np.cumsum(x,1))) for x in [cost,hits,cost==5,hits&~prev]]+
                      [np.log1p(st-at(np.maximum.accumulate(t*hits,1))),at(cost),at(f[:,:,24]),st/1500],-1).astype('f')

def prepare():
    from e30_train import dataset
    d,parts,_=dataset()
    offset=0
    store={}
    for stream,tag in enumerate(SPLITS):
        if tag=='archive':
            ids=parts['test']
            f=d['frames'][ids]
            st=np.nonzero(d['valid'][ids]&(f[:,:,25]==0))[1].reshape(len(ids),20)
            e=d['evidence'][ids[:,None],st]
            layout=d['layout'][ids]
        else:
            with np.load(D/(tag+'.npz')) as p:
                f,st,e,layout=[p[k] for k in ('frames','first','evidence','layout')]
                if tag=='ID':test=p['tape_task'],p['tape_episode']
                if tag=='OOD':
                    for field,ref in zip(('tape_task','tape_episode'),test):np.testing.assert_array_equal(p[field],ref)
            np.testing.assert_array_equal(e[:,0],0.)
        q,x=queries(f,st,layout,stream)
        assert q.shape[0]%2==0 and (q[::2,6]==1).all() and (q[1::2,6]==-1).all()
        note(tag,len(q),'rows',len(np.unique(q[:,0])),'pairs, old k20',
             len(np.unique(q[(q[:,1]==19)&(q[:,7]==5),0])))
        store.update({tag+'_q':q,tag+'_x':x,tag+'_e':e,tag+'_scalar':scalars(f,st)})
    write(D/'queries.npz',**store)
if __name__=='__main__':prepare()
