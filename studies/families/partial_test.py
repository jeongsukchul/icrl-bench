"""CPU invariants for partial context estimation. Run using the families environment."""
import jax
import jax.numpy as j
import numpy as np
from partial_agent import Partial,public
from partial_spec import HEADS

def test_marginal():
    key=jax.random.PRNGKey(51)
    target=j.array([[.1,.2,.3],[.2,-.3,.4]])
    mask=j.array([[True,True,False],[True,False,False]])
    values=j.where(mask,target,0.)
    hist=(j.zeros((2,4,3)),j.ones((2,4),bool))
    data=(*hist,values,mask)
    no=(*hist,j.zeros_like(values),j.zeros_like(mask))
    for head in HEADS:
        net=Partial(head,3,False)
        w=net.init(key,data,3,key,target)
        def run(data,mode=3,t=None):return net.apply(w,data,mode,key,t)
        np.testing.assert_allclose(run(data,3,target),run(data,3,target+mask*123))
        assert abs(float(run((*hist,target,j.ones_like(mask)),3,target)))<1e-6
        for mode in (1,2,3):
            np.testing.assert_array_equal(run(data,mode)[mask],values[mask])
            np.testing.assert_array_equal(run(no,mode),run(no,0))
        np.testing.assert_array_equal(run(data,1)[~mask],run(data,0)[~mask])
        print(head,'OK')

def test_causal():
    key=jax.random.PRNGKey(1)
    for env,width in ((90,21),(81,14),(86,19),(80,34),(82,65)):
        x=jax.random.normal(key,(2,3,4,width))
        lengths=j.array([[2,4,3],[1,2,3]])
        n=j.array([1,2])
        w=j.ones((96,64))
        prefix=public(env,x,lengths,n,w)
        changed=j.where(prefix[1].reshape(2,3,4,1),x,x+10)
        for a,b in zip(prefix,public(env,changed,lengths,n,w)):
            np.testing.assert_array_equal(a,b)
        print(env,'causal')
if __name__=='__main__':
    test_causal()
    test_marginal()
