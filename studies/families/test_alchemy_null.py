from unittest import TestCase
import numpy as np
import alchemy_null as m

class NullTest(TestCase):
    def toy(self,truth,tails):
        moves=np.tile(np.arange(8)[None,:,None],(2,1,6))
        moves[1,0,0]=1
        moves[0,0,1]=5
        moves[1,0,2]=5
        args=(np.array([0,0,0,0,0,10,0,0]),moves,np.array([1,2]),np.tile(np.arange(8),(2,1)),np.zeros((2,3),int))
        return m.branch(*args,truth,1,np.array(tails),True)
    def test_early(self):
        z=self.toy(0,[0,38,57])
        np.testing.assert_allclose(z,[0,10,0,10,1,1,1,0,0,1,0,0])
    def test_last(self):
        z=self.toy(0,[0,76,78,79])
        np.testing.assert_allclose(z,[0,0,10,10,1,0,1,0,0,1,0,0])
    def test_changed(self):
        z=self.toy(1,[0,38,57])
        self.assertEqual(np.ptp(z[:4]),0)
        self.assertFalse(z[4:].any())
    def test_gate(self):
        t={s:{k:dict(mean=.05,lo=.01,hi=.06) for k in ['strict','early','gain']} for s in ('ID','OOD')}
        self.assertTrue(m.decide(t).endswith('second choice supported'))
        t['OOD']['gain']['hi']=.049
        self.assertIn('below threshold',m.decide(t))
        t['OOD']['strict']['mean']=19/m.N
        self.assertIn('on hold',m.decide(t))
    def test_draw(self):
        m.setup()
        from official_bank import tables,native
        for kind in ['bottleneck3','random_bottleneck']:
            for seed in [4,22,31,48,75]:
                r=tables(native('rotation_and_'+kind,seed))
                z=m.evaluate(m.prior,r,True)
                self.assertEqual(len(z['metrics']),len(m.KEYS))
                r['world'][:]=0
                np.testing.assert_array_equal(m.evaluate(m.prior,r,False)['trace'],z['trace'])
