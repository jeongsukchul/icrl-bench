from unittest import TestCase
import numpy as np
import alchemy_mass as m
class PublicMass(TestCase):
    def test_weights(self):
        w=np.array([1,48,4])
        prob=.5*w/9216+.5/5232
        actual=m.weights(w)[1]
        np.testing.assert_allclose(actual/actual.sum(),prob/prob.sum())
    def test_sequences(self):
        moves=np.repeat(np.arange(8)[None,:,None],6,2)
        moves[0,0,0]=2
        moves[0,2,2]=3
        x=m.simulate(moves,np.arange(8)[None],np.array([[0,4,5]]),np.array([[1,3,0],[0,0,0]]),True)
        np.testing.assert_array_equal(x,[[3*81*81+4*81,0]])
    def test_ties(self):
        codes=np.array([361,362,722,1083])
        opts=np.array([[1,1,1,0],[0,0,0,1]],bool)
        q,s=m.design(codes,opts)
        self.assertTrue(s)
        np.testing.assert_allclose(q,[.125,.125,.25,.5])
        opts[1,2]=True
        self.assertFalse(m.design(codes,opts)[1])
    def test_gate(self):
        data={'ID':{'mix_gain':dict(lo=-.019,hi=-.01)},'OOD':{'switch':dict(mean=.05,hi=.06),'conditional':dict(lo=.01,hi=.04)}}
        self.assertIn('supported',m.decide(data))
        data['ID']['mix_gain']['lo']=-.02
        self.assertIn('on hold',m.decide(data))
        data['OOD']['switch']['hi']=.049
        self.assertIn('below threshold',m.decide(data))
    def test_instances(self):
        m.setup()
        from official_bank import tables,native
        for kind in ['bottleneck3','random_bottleneck']:
            for seed in [4,21,77]:
                r=tables(native('rotation_and_'+kind,seed))
                row=m.evaluate(m.prior,r,True)
                self.assertTrue(np.all(row['metrics'][:3]<=0))
                r['world'][:]=0
                np.testing.assert_array_equal(m.evaluate(m.prior,r,False)['opt'],row['opt'])
