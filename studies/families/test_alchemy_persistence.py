from unittest import TestCase
import numpy as np
import alchemy_persistence as m

class Persistence(TestCase):
    def test_subsequence(self):
        ix=lambda a,b,c:np.flatnonzero(m.CODES==a*361+b*19+c).item()
        self.assertFalse(m.KEEP[ix(1,7,1)])
        self.assertTrue(m.KEEP[ix(1,7,2)])
        np.testing.assert_array_equal(m.LOCAL[ix(1,7,2),0],[1,2,0])
    def test_strict(self):
        x=np.array([[5,5,2],[4,3,1],[2,4,4]])
        np.testing.assert_array_equal(m.select(x),[[0,1,0],[0,1,0],[1,0,0],[0,1,1]])
    def test_gate(self):
        stats={sp:{pre+'_'+k:dict(mean=.05,lo=.01,hi=.07) for k in ('gain','switch') for pre in ('step','pair')} for sp in ('ID','OOD')}
        self.assertTrue(m.decide(stats).endswith('keeping twice supported'))
        stats['OOD']['step_gain']['hi']=.049
        self.assertIn('not entered',m.decide(stats))
        stats['OOD']['step_switch']['mean']=19/m.N
        self.assertIn('on hold',m.decide(stats))
    def test_marginals(self):
        moves=np.repeat(np.arange(8)[None,:,None],6,axis=2).repeat(2,axis=0)
        moves[0,0,0]=1
        moves[1,1,1]=2
        moves[0,2,2]=3
        pay=np.arange(8)
        codes,val=m.objectives(pay,moves,np.array([1,1]),np.tile(np.arange(8),(2,1)),np.zeros((2,3),int),np.arange(6),True)
        np.testing.assert_allclose(val[:,codes==361+2*19+3].ravel(),[.875,.5,.5])
    def test_draws(self):
        m.setup()
        from official_bank import tables,native
        for kind in ['bottleneck3','random_bottleneck']:
            for seed in [4,21,77]:
                r=tables(native('rotation_and_'+kind,seed))
                row=m.evaluate(m.prior,r,True)
                r['world'][:]=0
                np.testing.assert_array_equal(m.evaluate(m.prior,r,False)['opt'],row['opt'])
