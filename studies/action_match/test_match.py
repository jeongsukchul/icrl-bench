"""CPU-only synthetic validation for scalar adjustment and masked, asynchronous batches."""
import unittest
import numpy as np
import jax
import jax.numpy as j
from matching import solve,variance,CHUNK,FIELDS,calibrate
from unittest.mock import patch

class Check(unittest.TestCase):
    def test_correct_branch_and_bound(self):
        t=j.array([1., 2.7, .00001, 8192.])
        scale,pred,ok=jax.jit(lambda x:solve(lambda s:s*s,x))(t)
        np.testing.assert_array_equal(ok,[True,True,False,False])
        np.testing.assert_allclose(scale,[1.,np.sqrt(2.7),.03125,64.],rtol=.003)
        np.testing.assert_allclose(pred[:2],t[:2],rtol=.006)
    def test_first_bracket(self):
        s,_,ok=solve(lambda x:(x-3.)**2,j.array([2.,3.]))
        self.assertTrue(ok.all())
        np.testing.assert_allclose(s,3-np.sqrt([2.,3.]),rtol=.003)
    def test_conditional_covariance(self):
        x=np.random.default_rng(12).normal(size=(4,256,2)).astype('float32')
        np.testing.assert_allclose(variance(j.array(x)).sum(-1),
               [np.cov(row.T).trace() for row in x],rtol=1e-6)
    def test_packed(self):
        n=3*CHUNK
        x=j.arange(n,dtype=j.float32)[:,None]+1.
        def identify(ctrl,cfg,stats,heads,cg,cf,p,k,head):
            return j.broadcast_to(cg,(len(cg),len(FIELDS)))
        active=j.arange(n)%3==0
        with patch('matching.compare',identify):
            for mask in (active, ~active, (j.arange(n)<13),j.zeros(n,bool),j.ones(n,bool)):
                r=calibrate(None,None,None,None,[x,x],x,x,False,mask)
                np.testing.assert_array_equal(r[:,0],np.where(mask,x[:,0],0.))
if __name__=='__main__':
    assert jax.default_backend()=='cpu'
    unittest.main()
