import unittest
import room_transfer as r
import numpy as np
class Transfer(unittest.TestCase):
    def test_control(self):
        x=np.full((2,3,3,80),5.)
        x[:,np.eye(3,dtype=bool)]=10
        ix=np.tile(np.arange(80),(10,1))
        q=r.analyze(x,ix)
        self.assertEqual(q['M']['mean'],0)
        self.assertTrue(r.judge(q).startswith('supported'))
        x[:,~np.eye(3,dtype=bool)]=4
        self.assertTrue(r.judge(r.analyze(x,ix)).startswith('rejected'))
        x[:,np.eye(3,dtype=bool)]=0
        self.assertTrue(r.judge(r.analyze(x,ix)).startswith('on hold'))
    def test_boundary(self):
        for d in range(2):
            a=r.bank(d,42)
            for n,f in enumerate(r.donors(d)):
                u,i=divmod(n,3)
                with np.load(f) as z:
                    for k in range(40):
                        selected=(z['reward'][:,:,:k]==0).all(-1)
                        np.testing.assert_array_equal(a['cut'][i]>k,selected)
                        np.testing.assert_array_equal(a['prefix'][u,i,:,:,k],z['actions'][:,:,k]*selected[...,None])
