import unittest
import numpy as np
import alchemy_public_ties as p

class PublicTies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=p.Prior()
    def test_public_replay(self):
        r=p.tables(p.native('rotation_and_random_bottleneck',23))
        d=p.evaluate(self.f,r)
        r['world'][:]=0
        self.assertTrue(np.array_equal(d['prob'],p.evaluate(self.f,r)['prob']))
        self.assertTrue(np.allclose(d['prob'].sum(1),1))
    def test_ood(self):
        r=p.tables(p.native('rotation_and_bottleneck3',34))
        d=p.evaluate(self.f,r)
        self.assertTrue((d['metrics'][:4]>=0).all())
    def test_posterior(self):
        f=self.f
        view=f.view[0]
        h=np.array([0,1,2]*5)
        m,w,v,x=f.condition(view[h],np.zeros(12,int),view[[4,2,5]])
        self.assertTrue((v[np.arange(len(w))[:,None],x]==view[[4,2,5]]).all())
        for j in range(3):
            nodes=np.argmax(v==view[j],1)
            self.assertTrue((m[np.arange(len(w)),nodes,0]==nodes).all())
    def test_response_value(self):
        v=np.zeros((3,19),int)
        v[:2,1]=10
        v[2,2]=15
        a,b=p.branch_stats(np.array([1,1,2]),np.array([2,3,3]),v)
        self.assertEqual(a,(50,10,40))
        self.assertEqual(list(b.argmax(1)),[1,2,2])
    def test_verdict(self):
        t={k:dict(mean=.1,lo=.01,hi=.2) for k in p.KEYS}
        both=dict(ID=t,OOD=t)
        self.assertIn('supported',p.decide(both))
        t['Plan_Gini']['hi']=.04
        self.assertIn('below threshold',p.decide(both))
        t['changed_U']['mean']=19/1024
        self.assertIn('too few samples',p.decide(both))
