"""Reconstruct only transitions directly witnessed in consecutive public frames."""
import ctypes as ct
import numpy as np

def public_graph(tokens,query):
    n=len(query)
    h=tokens.reshape(n,9,20,83)
    obs=np.concatenate((tokens[:,:,:15].reshape(n,540,5),query[:,None,:15].reshape(n,3,5)),axis=1)
    assert np.isfinite(obs).all() and (obs[:,-3:,4]==0).all()
    # Compress perceived states separately per row, with no task code or other worlds.
    states=obs[:,:,:4].copy()
    states[states==0]=0
    r,c=np.nonzero(obs[:,:,4])
    states[r,c]=states[r,-1]
    ids=np.empty((n,543),np.int32)
    pay=np.zeros((n,8),np.int32)
    for i,x in enumerate(states):
        _,first,inv=np.unique(x.view('V'+str(x.itemsize*4)).ravel(),return_index=True,return_inverse=True)
        assert 1<=len(first)<=8
        ids[i]=inv
        pts=np.rint(x[first,3]*3).astype(int)
        assert np.isin(pts,[-3,-1,1,3]).all()
        pay[i,:len(first)]=np.where(pts==3,15,pts)
    moves=np.broadcast_to(np.arange(8,dtype=np.int32)[None,:,None],(n,8,6)).copy()
    hist=ids[:,:540].reshape(n,9,20,3)
    acts=h[:,:,:19,41:81].argmax(-1)
    r,k,t=np.where((acts>0)&((acts-1)%13>0))
    j,s=np.divmod(acts[r,k,t]-1,13)
    color=np.rint((h[r,k,t,15+2*(s-1)]+1)*3).astype(int)
    assert np.all((color>=0)&(color<6))
    past=hist[r,k,t,j]
    seen=hist[r,k,t+1,j]
    moves[r,past,color]=seen
    np.testing.assert_array_equal(moves[r,past,color],seen)
    slots=np.rint((query[:,15:39:2]+1)*3).astype(np.int32)
    return moves,pay,slots,ids[:,-3:]

def solve(fn,moves,pay,slots,stones):
    n=len(pay)
    inp=[np.ascontiguousarray(x,np.int32) for x in (moves,pay,slots,stones)]
    assert [x.shape for x in inp]==[(n,8,6),(n,8),(n,12),(n,3)]
    for i,lim in [(0,8),(2,6),(3,8)]:assert inp[i].min()>=0 and inp[i].max()<lim
    out=np.empty((n,92),np.int32)
    fn(n,*[x.ctypes.data_as(ct.c_void_p) for x in inp+[out]])
    q,free,cost=np.split(out,[40,80],axis=1)
    assert (cost>=0).all() and (free>=q).all() and q.min()>=-3 and free.max()<=45
    np.testing.assert_array_equal(q[:,0],q.max(1))
    return q,free,cost

def plan(fn,tokens,query):
    moves,pay,slots,stones=public_graph(tokens,query)
    q,free,cost=solve(fn,moves,pay,slots,stones)
    no_edges=np.broadcast_to(np.arange(8)[None,:,None],moves.shape)
    inv,_,zero=solve(fn,no_edges,pay,slots,stones)
    assert not zero.any()
    return dict(actual=q,free=free,cost=cost,inventory=inv)
