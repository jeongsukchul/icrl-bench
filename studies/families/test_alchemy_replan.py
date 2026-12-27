from unittest import TestCase
import numpy as np
import alchemy_replan as m
from alchemy_persistence import KEEP

class Replan(TestCase):
    def test_filter(self):
        for a,b,c in m.TRIPLES[KEEP&m.NO_ABA]:
            vals=[x for x in (a,b,c) if x]
            self.assertEqual(len(vals),len(set(vals)))
    def test_common(self):
        mask=m.first_choices(np.array([[1,1,0],[0,1,1]]))
        np.testing.assert_array_equal(mask,[[0,1,0],[0,1,0]])
        mask=m.first_choices(np.array([[2,2,0],[0,1,2]]))
        np.testing.assert_array_equal(mask,[[0,1,0],[0,0,1]])
    def test_branch(self):
        # A public signal from the first pour reveals which second action wins.
        moves=np.tile(np.arange(8)[None,:,None],(2,1,6))
        moves[0,0,0]=1
        moves[0,1,1]=5
        moves[1,0,2]=5
        val=np.array([0,0,0,0,0,10,0,0])
        for t in (0,1):
            args=(val,moves,np.ones(2,int),np.tile(np.arange(8),(2,1)),np.zeros((2,3),int),t)
            np.testing.assert_allclose(m.continuation(*args,1,np.array([0,38,57])),[10,5])
            np.testing.assert_allclose(m.continuation(*args,0,np.array([0])),[0,0])
    def test_last(self):
        moves=np.tile(np.arange(8)[None,:,None],(2,1,6))
        moves[0,0,1]=1
        moves[0,1,2]=5
        moves[1,0,3]=5
        args=(np.array([0,0,0,0,0,10,0,0]),moves,np.ones(2,int),np.tile(np.arange(8),(2,1)),np.zeros((2,3),int),1)
        np.testing.assert_allclose(m.continuation(*args,1,np.array([0,38,41,42])),[10,5])
    def test_decision(self):
        t={'OOD':{'gain':dict(mean=.05,lo=.01,hi=.06),'switch':dict(mean=20/m.N)},'ID':{'gain':dict(mean=.01)}}
        self.assertTrue(m.decide(t).endswith('supported'))
        t['OOD']['gain']['hi']=.049
        self.assertTrue(m.decide(t).endswith('below threshold'))
        t['OOD']['switch']['mean']=19/m.N
        self.assertTrue(m.decide(t).endswith('on hold'))
    def test_real(self):
        m.setup()
        from official_bank import tables,native
        for kind in ['bottleneck3','random_bottleneck']:
            for seed in [2,3,21,77]:
                r=tables(native('rotation_and_'+kind,seed))
                z=m.evaluate(m.prior,r,True)
                r['world'][:]=0
                np.testing.assert_array_equal(m.evaluate(m.prior,r,False)['metrics'],z['metrics'])
