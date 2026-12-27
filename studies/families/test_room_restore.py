import unittest
import numpy as np
import room_restore as r

class RestoreTest(unittest.TestCase):
    def test_time_and_restore(self):
        first=np.array([1,199,200,201,399,400,7999,8000,8001])
        left=r.boundaries(first,True)
        self.assertFalse(r.boundaries(first,False).any())
        np.testing.assert_array_equal((left>0).sum(1),[0,0,0,199,1,0,1,0,0])
        self.assertEqual(left[3,200],0)
        self.assertEqual(left[3,201],200)
        self.assertEqual(left[3,400],0)
        self.assertEqual(r.audit(left>0,first),0)
        bad=left>0
        bad[3,200]=bad[2,702]=bad[-1,7999]=True
        self.assertEqual(r.audit(bad,first),3)
    def test_contributions(self):
        diff=np.zeros((3,40))
        diff[0,1:4]=[18,-9,5]
        diff[1,39]=1
        z=r.decompose(diff,np.array([201,7999,8001]))
        np.testing.assert_array_equal(z['discovery'],[18,1,0])
        np.testing.assert_array_equal(z['next'],[-9,0,0])
        np.testing.assert_array_equal(z['later'],[-4,0,0])
    def test_verdict(self):
        c=dict(mean=1,ci=[0.01,2],models=[1,1,1],banks=[1,1])
        def dec(bad=0,**kw):
            return r.judge({'ID':{'ASTEROIDRestore':dict(mean=0,ci=[-1,1])},'OOD':{'ASTEROIDRestore':{**c,**kw}}},bad).split(' · ')[0]
        self.assertEqual(dec(),'supported')
        self.assertEqual(dec(models=[1,2,0]),'on hold')
        self.assertEqual(dec(banks=[-1,3]),'on hold')
        self.assertEqual(dec(mean=.3,ci=[0,.99]),'rejected')
        self.assertEqual(dec(1,mean=.3,ci=[0,.99]),'on hold')
        self.assertEqual(dec(mean=.3,ci=[0,1]),'on hold')
