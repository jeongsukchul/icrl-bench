import unittest
import numpy as np
import room_crossseed as x

class CrossSeedTest(unittest.TestCase):
    def test_separation(self):
        route=np.array([15.,11.,-10.])
        model=np.array([20.,10.,-2.])
        mat=route[:,None]+model
        self.assertEqual(x.decompose(mat),dict(route=25,model=22,diagonal=47))
        mat[0,2]+=8
        self.assertEqual(x.decompose(mat),dict(route=29,model=18,diagonal=47))
    def test_support(self):
        m=dict(mean=7.,ci=[1.,10.],seeds=[3.,8.,10.],pairs=20)
        def test(**keys):return x.verdict({**m,**keys}).split(' · ')[0]
        self.assertEqual(test(),'supported')
        self.assertEqual(test(pairs=19),'on hold')
        self.assertEqual(test(seeds=[None,5.,6.],ci=[0,6]),'on hold')
        self.assertEqual(test(mean=5.,ci=[2,7]),'on hold')
        self.assertEqual(test(mean=1.,ci=[-2,6]),'rejected')
        self.assertEqual(test(seeds=[0,10,11]),'on hold')
        c=dict(A=dict(pooled=m,by_model=[2,10,9]),B=dict(pooled=dict(ci=[-2,2])))
        self.assertTrue(x.qualifies(c))
        c['B']['pooled']['ci'][0]=-2.01
        self.assertFalse(x.qualifies(c))
    def test_weighted(self):
        ids=np.array([[0,1,0,0,42],[0,1,1,0,43],[0,1,0,0,44],[0,1,1,0,44]])
        vals=np.array([[1.,2.,1.],[2.,4.,-1.],[3.,6.,-3.],[6.,1.,1.]])
        q=x.summarize(vals,ids,np.array([[0,0],[0,1],[1,1]]))
        self.assertEqual(q['M']['mean'],3.5)
        self.assertEqual(q['M']['seeds'],[0.,3.,5.5])
        self.assertEqual(q['by_model'],[3.,3.25,-0.5])
