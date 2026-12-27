"""Fast CPU checks for the success split and the training loss mask."""
import numpy as np
from commit_direct import pack,minibatches
from commit_specs import SEEDS,methods,TASKS
from commit_dark import donor_history

def test_mask():
    n,t=8,12
    ep=np.tile(np.repeat([0,1,2],4),(n,1))
    query=np.broadcast_to(np.arange(t)[None,:,None],(n,t,2))
    x=np.concatenate([query,np.zeros_like(query)],2)
    x[:,2,-1]=x[:,6,-1]=1
    batch=pack((x,query,query,np.ones((n,t),bool),ep),3)
    h,valid,q,y=minibatches(batch,np.random.default_rng(5),10,4)
    assert np.all(q>=8) and np.array_equal(q,y)
    assert (h[...,0][valid]<np.broadcast_to(q[...,0,None],valid.shape)[valid]).all()
    np.testing.assert_array_equal(h[:,:,18,0],np.full((10,64),2))
    np.testing.assert_array_equal(h[:,:,19,0],np.full((10,64),6))

def test_donor(monkeypatch):
    import commit_dark as dp
    n=256
    first=np.arange(n)%21
    first[:10]=17
    frame=np.zeros((1500,n,34),'f')
    frame[:,:,0]=np.arange(n)
    frame[:,:,33]=np.arange(n)
    start=np.zeros((1500,n),bool)
    start[::75]=True
    def fake(w,x,t):
        x=np.asarray(x)
        return x[t,np.arange(n)]
    monkeypatch.setattr(dp,'reconstruct',fake)
    d,h,_=donor_history(None,frame,start,first,np.arange(n))
    assert (first==first[d]).all()
    assert np.all(d[first<19]!=np.arange(n)[first<19])
    np.testing.assert_array_equal(h[:,0],np.arange(n))
    np.testing.assert_array_equal(h[:,33],d)
def test_methods():
    for e in TASKS:
        assert len(set(methods(e)))==len(methods(e))
        assert {'DPT','ASTEROID','FMBase','FMHold','GaussianHold'}<=set(methods(e))
    assert len(SEEDS)==3
