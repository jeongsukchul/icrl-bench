"""Recompute hard, permutation-invariant hazard coverage from generated maps."""
import sys
import numba
import numpy as np
from common import ROOT,write,note
from e34_data import D,SEEDS,MODELS,NAMES,ES,PREV
KINDS=('old','all','future','near')

@numba.njit(parallel=True)
def hits(maps,q,x):
    out=np.zeros((7,len(q),2),np.uint8)
    for z in numba.prange(7*len(q)):
        a=z//len(q)
        i=z%len(q)
        p,k,y,_=q[i]
        for side in range(2):
            lane=2*p+side
            total=0
            for j in range(128):
                for h in range(1,9):
                    dx=maps[a,lane,k,j,h,0]-x[i,0]
                    dy=maps[a,lane,k,j,h,1]-x[i,1]
                    if dx*dx+dy*dy<.04:
                        total+=1
                        break
            out[a,i,side if y==1 else 1-side]=total
    return out

def main(s):
    assert s in SEEDS
    out=dict(seed=s,eval_seed=ES,methods=np.array(NAMES))
    for sp in ('ID','OOD'):
        with np.load(D/f'{sp}.npz') as pack:
            data=dict(pack)
        with np.load(PREV/f'{sp}.npz') as pack:
            frames=pack['frames']
        for kind in KINDS:
            q=data[kind+'_q']
            x=data[kind+'_x']
            p,k,y,t=q.T
            np.testing.assert_array_equal(x,frames[2*p,t,30:32]*1.5)
            assert (y[::2]==1).all() and (y[1::2]==-1).all()
            np.testing.assert_array_equal(q[::2,:2],q[1::2,:2])
            for side in (0,1):
                lane=p*2+side
                label=y==(1-2*side)
                np.testing.assert_array_equal(frames[lane,t,28],5*label)
                np.testing.assert_array_equal((np.linalg.norm(data['layout'][lane,1:]-x[:,None],axis=-1)<.2).any(1),label)
                if kind in ('old','all'):
                    assert (t<=data['first'][lane,k]-2).all()
                    if kind=='old':assert (t<=data['first'][lane,k-4]).all()
                else:assert (t>data['first'][lane,k]).all()
            out[sp+'_'+kind+'_q']=q
        for tag in MODELS:
            folder=D/f'{s}-{tag}'
            with np.load(folder/'progress.npz') as pack:
                train,val=pack['train'],pack['val']
                assert train.shape==(600,5,2) and val.shape==(13,5,2)
                out[tag+'_train']=train
                out[tag+'_val']=val
            maps=np.load(folder/f'{sp}.npy',mmap_mode='r')
            assert maps.shape==(7,256,20,128,9,2)
            goal=maps[:,:,:,:,0,:].mean(3)
            out[sp+'_'+tag+'_goal']=np.linalg.norm(goal-data['layout'][None,:,None,0],axis=-1)
            for kind in KINDS:
                q,x=data[kind+'_q'],data[kind+'_x']
                values=hits(maps,q,x)
                assert values.max()<=128
                # Empty history has identical memory and paired observations.
                if kind in ('future','near'):
                    empty=values[:,q[:,1]==0]
                    assert (empty[:,:,0]==empty[:,:,1]).all()
                out[sp+'_'+tag+'_'+kind]=values
            note(s,sp,tag,'verified')
    write(ROOT/f'raw/E34-{s}.npz',**out)
if __name__=='__main__':main(int(sys.argv[1]))
