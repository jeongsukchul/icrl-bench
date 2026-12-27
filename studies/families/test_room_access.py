"""E337 decision edges and pair-weighted resampling."""
import unittest
import numpy as np
from room_access import verdict, effect, BASE, ARMS


class AccessTest(unittest.TestCase):
    def test_registered_edges(self):
        def decide(mean=7, lo=1, hi=9, lower=-2, upper=0, seeds=(1, 10, 10), n=20):
            a=dict(pairs=n, mean=mean, ci=[lo,hi], seeds=seeds)
            b=dict(ci=[lower,upper])
            return verdict(dict(A=a,B=b)).split(' · ')[0]
        self.assertEqual(decide(), 'supported')
        self.assertEqual(decide(n=19,lower=-4,upper=-3), 'on hold')
        self.assertEqual(decide(seeds=(2,None,8),mean=5,hi=6), 'on hold')
        self.assertEqual(decide(seeds=(0,2,19)), 'on hold')
        self.assertEqual(decide(lo=0), 'on hold')
        self.assertEqual(decide(mean=6,hi=7), 'on hold')
        self.assertEqual(decide(mean=6,hi=6.99), 'rejected')
        self.assertEqual(decide(lower=-4,upper=-2), 'on hold')
        self.assertEqual(decide(lower=-4,upper=-2.01), 'rejected')

    def test_unbalanced_pairs_with_empty_draw(self):
        ids=np.array([[0,1,0,0,42],[0,1,0,1,43],[0,1,1,0,44]])
        boot=np.array([[2,2,2],[0,0,1],[1,1,0],[0,2,2],[1,2,2]])
        v=effect(np.array([1.,3.,8.]),ids,boot)
        self.assertEqual(v['mean'],4)
        self.assertEqual(v['seeds'],[1.,3.,8.])
        self.assertEqual(v['pairs'],2)
        np.testing.assert_allclose(v['ci'],np.percentile([16/5,5,2,8],[2.5,97.5]))

    def test_matching_full(self):
        self.assertEqual(len(set(ARMS)),13)
        for name,b in zip(ARMS,BASE):
            self.assertEqual(name.replace('Policy','Full').replace('Estimator','Full'),ARMS[b])


if __name__=='__main__':
    unittest.main()
