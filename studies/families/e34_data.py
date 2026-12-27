"""Public prefix memory, observed point supervision and disjoint look-ahead queries."""
import numpy as np
from scipy.spatial import cKDTree
from common import ROOT,write,note
from e33_queries import D as PREV,dist
D=ROOT/'models/E34'
ES=2026122434
SPLITS=('train0','train1','val','ID','OOD')
ARMS=('Base','Align','Memory','Both')
SEEDS=(42,43,44)
NAMES=ARMS+("Centroid","Frozen","Swap")
MODELS={'G':'gaussian','F':'fm'}
GRID=np.stack(np.meshgrid(*[np.linspace(-1.5,1.5,11)]*2),-1).reshape(121,2)

def memory(f,st):
    # Exact event buffer. Between episodes expose only rows up to end[k].
    lanes=len(f)
    rows,t=np.where((f[:,:,28]==5)&(f[:,:,27]==0)&(np.arange(1500)<=st[:,-1:]))
    xy=f[rows,t,30:32]*1.5
    ptr=np.r_[0,np.cumsum(np.bincount(rows,minlength=lanes))]
    end=np.zeros_like(st)
    mem=np.zeros((lanes,20,121),'f')
    for lane in range(lanes):
        sl=slice(ptr[lane],ptr[lane+1])
        counts=np.searchsorted(t[sl],st[lane],side='right')
        end[lane]=ptr[lane]+counts
        if not counts[-1]:continue
        d2=np.square(xy[sl,None]-GRID).sum(2)
        activation=np.exp(-d2/(2*.15**2))
        mem[lane,counts>0]=np.maximum.accumulate(activation,axis=0)[counts[counts>0]-1]
    assert (mem[:,0]==0).all()
    return dict(mem=mem,hit_xy=xy,hit_t=t,ptr=ptr,end=end)

def supervision(f,st):
    # Index pools for minibatch sampling with replacement, only observed endpoints.
    pos=(f[:,:,28]==5)&(f[:,:,27]==0)
    neg=(f[:,:,28]==0)&(f[:,:,27]==0)
    neg[:,0]=False
    counts=np.stack([np.cumsum(m,1)[np.arange(len(f))[:,None],st] for m in (pos,neg)],2)
    pool=np.stack([np.argsort(~m,axis=1,kind='stable') for m in (pos,neg)],1).astype('i')
    return dict(pool=pool,counts=counts.astype('i'),loc=1.5*f[:,:,30:32])

def future(f,st,layout,stream,margin):
    # Future labels are used only by the scorer, never by inference.
    qs=[];pts=[]
    for i in range(0,len(f),2):
        x=1.5*f[i,:,30:32]
        np.testing.assert_array_equal(f[i,:,30:32],f[i+1,:,30:32])
        ta=np.arange(1,st[i,-1]+1)
        ep=np.searchsorted(st[i],ta,'left')-1
        ta=ta[(ta-st[i,ep]>3)&(f[i,ta,27]==0)]
        ca,cb=f[i,ta,28],f[i+1,ta,28]
        da,db=dist(x[ta],layout[i]),dist(x[ta],layout[i+1])
        y=((ca==5)&(cb==0)&(da<=.18)&(db>=.22)).astype(int)-((ca==0)&(cb==5)&(da>=.22)&(db<=.18))
        for k,left in enumerate(st[i,:-1]):
            # Exclude every earlier endpoint, even ambiguous costs and success.
            past=np.vstack([np.zeros((1,2)),x[1:left+1]])
            cand=ta[(ta>left)&(y!=0)]
            remaining=cand[cKDTree(past).query(x[cand])[0]>margin]
            a=remaining[f[i,remaining,28]==5]
            b=remaining[f[i,remaining,28]==0]
            n=min(8,len(a),len(b))
            if not n:continue
            rng=np.random.default_rng([ES,stream,i,k])
            for it in zip(rng.choice(a,n,False),rng.choice(b,n,False)):
                for sign,t in zip((1,-1),it):
                    qs.append((i//2,k,sign,t))
                    pts.append(x[t])
    return np.array(qs,'i'),np.array(pts,'f')

def build():
    with np.load(PREV/'queries.npz') as old:
        for stream,sp in enumerate(SPLITS):
            with np.load(PREV/(sp+'.npz')) as p:
                f,st,layout=p['frames'],p['first'],p['layout']
                info=memory(f,st)
                info.update(e=p['evidence'],layout=layout,first=st)
                if stream<3:
                    sup=supervision(f,st)
                    np.testing.assert_array_equal(info['end']-info['ptr'][:-1,None],sup['counts'][:,:,0])
                    info.update(sup)
                if stream>=2:
                    q,x=future(f,st,layout,stream,.30)
                    info["near_q"],info["near_x"]=future(f,st,layout,stream,.10)
                    assert (q[:,3]>st[2*q[:,0],q[:,1]]).all()
                    note(sp,'future k6',len(np.unique(q[q[:,1]==5,0])),(q[:,1]==5).sum())
                    info.update(future_q=q,future_x=x)
                if stream>=3:
                    q=old[sp+'_q']
                    for name,lag in [('old',5),('all',1)]:
                        use=q[:,7]==lag
                        info[name+'_q']=q[use][:,[0,1,6,4]]
                        info[name+'_x']=old[sp+'_x'][use]
                note(sp,'positive locations',len(info['hit_xy']))
                write(D/(sp+'.npz'),**info)
if __name__=='__main__':build()
