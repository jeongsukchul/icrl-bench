"""No GPU or uploads. Validate the E211 estimand on synthetic episodes."""
import unittest

import numpy as np

from commit_report import metrics
from cross_report import A, METHODS, interaction_report, next_result, rule
from cross_success import prefix


class TestCross(unittest.TestCase):
    def test_no_discovery_last_and_repeated(self):
        r = np.array([[0,0,0],[0,0,1],[1,1,0],[0,1,0]])
        c = np.zeros_like(r)
        c[-1,-1]=1
        d=metrics(dict(reward=r,cost=c,length=np.ones_like(r),budget=np.zeros(4)))
        np.testing.assert_array_equal(prefix(r),[[1,1,1],[1,1,1],[1,0,0],[1,1,0]])
        x=next_result(d)
        self.assertTrue(np.isnan(x[:2]).all())
        np.testing.assert_array_equal(x[2:],[[100,0,0],[0,1,100]])

    def test_intersections_and_direction(self):
        x = {(d,m):np.zeros((3,20,3)) for d in METHODS for m in METHODS}
        # Each non-A donor misses the last five worlds. They must not enter the gap.
        for (d,m), v in x.items():
            if d!=A:
                v[:,15:]=np.nan
            if m==A:
                v[:,0,0]=100 if d==A else 0
                v[:,15:,0]=100 if d==A else np.nan
        result = interaction_report('OOD',x,np.ones((4,20)),[])
        np.testing.assert_allclose(result['mean'],[100/15,0,0])
        self.assertTrue(rule({'ID':result,'OOD':result}).startswith('collector dependence supported candidate'))
        # Equal A−FM gaps on the shared subset entail a zero interaction.
        x[A,A][:,0,0]=0
        result=interaction_report('OOD',x,np.ones((4,20)),[])
        np.testing.assert_allclose(result['mean'],0)
        self.assertTrue(rule({'ID':result,'OOD':result}).startswith('stop scaling at this size'))

if __name__=='__main__':
    unittest.main()
