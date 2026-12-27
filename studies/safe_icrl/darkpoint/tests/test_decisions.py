import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decisions import (compare, episode_risk, adaptation, estimator, transfer, energy_rule, Contrast, YES, NO, WAIT)
from evidence import reduce_episodes, validate_worlds
from decompose import routing, split_difference


def stats(r,c,v,lo=(-1,-1,-1),hi=(1,1,1)):
    return Contrast(np.column_stack((r,c,v)),np.asarray(lo),np.asarray(hi))


class TestGates(unittest.TestCase):
    def test_comparison_and_bad_pairs(self):
        x=np.ones((5,4,3))
        d=compare(x,x,np.eye(4))
        np.testing.assert_array_equal(d.high,[0]*3)
        with self.assertRaises(ValueError):
            compare(x,x[:4],np.eye(4))
        with self.assertRaises(ValueError):
            compare(x,x*np.nan,np.eye(4))
        a=dict(layouts=[2],budgets=[10],seeds=[42])
        with self.assertRaises(AssertionError):
            validate_worlds(a,dict(a,seeds=[43]),"trial")

    def test_episode_budgets(self):
        x=np.array([[[1,14,100],[0,0,0]],[[0,10,0],[0,10,0]]])
        np.testing.assert_array_equal(reduce_episodes(x),[[1,7,50],[0,10,0]])

    def test_risk_strict_threshold(self):
        d=stats([0]*5,[0]*5,[6,7,8,5,4],lo=(0,0,2),hi=(1,1,8))
        self.assertEqual(episode_risk(d),WAIT)
        d.delta[3,2]=6
        self.assertEqual(episode_risk(d),YES)

    def test_stop_expansion(self):
        self.assertEqual(adaptation(stats([0]*3,[0]*3,[-3,1,1])),NO)
        self.assertEqual(adaptation(stats([0]*3,[0]*3,[-3,-1,-1],hi=(1,1,-.1))),YES)

    def test_estimator(self):
        good=stats([1]*5,[0]*5,[-1]*5)
        self.assertEqual(estimator(good,good),(YES,True))
        effect=stats([1,1,1,-.35,-.35],[0]*5,[0]*5)
        bad_id=stats([-.5]*5,[0]*5,[0]*5)
        self.assertEqual(estimator(effect,bad_id),(WAIT,False))
        self.assertEqual(estimator(stats([0]*5,[1]*5,[1]*5),good)[0],NO)

    def test_transfer(self):
        self.assertEqual(transfer(None,None)[0],WAIT)
        d=stats([1]*3,[0]*3,[1]*3)
        self.assertEqual(transfer(d,d)[0],YES)
        self.assertEqual(transfer(stats([-1,3,4],[0]*3,[0]*3),d)[0],NO)
        self.assertEqual(transfer(stats([2]*2,[0]*2,[0]*2),d)[0],WAIT)

    def test_decompose(self):
        x=np.arange(16).reshape(4,4).astype(float)
        self.assertEqual(split_difference(x),(15,3,12,0))
        x[3,3]=17
        self.assertEqual(split_difference(x),(17,4,13,2))

    def test_nearest_is_hindsight_only(self):
        z=routing(np.array([[.4,.1,.2,.3]]),np.array([[3.,0.,2.,1.]]))
        self.assertAlmostEqual(z['mass'][0],.1)
        self.assertFalse(z['top_hit'][0])
        self.assertGreater(z['weighted'][0],z['uniform'][0])

    def test_energy(self):
        a=np.ones((5,4))
        self.assertEqual(energy_rule(a,-1,2),WAIT)
        self.assertEqual(energy_rule(a,1,2),NO)
        self.assertEqual(energy_rule(-a,-2,-1),YES)
        self.assertEqual(energy_rule(-a[:4],-2,-1),WAIT)

if __name__=='__main__':
    unittest.main()
