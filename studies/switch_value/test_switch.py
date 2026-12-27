"""Run with python -m unittest discover -s studies/switch_value."""
import unittest
import numpy as np
from score import top,fit,prep,eval_metrics
from common import METHODS

class Tests(unittest.TestCase):
    def test_ties(self):
        np.testing.assert_array_equal(top(np.ones(256)),np.full(256,.25))
        np.testing.assert_array_equal(top(np.array([0,3,2,5,3,2,2,2])),[0,.5,0,1,.5,0,0,0])

    def test_budget_before_mixing(self):
        z={'r':np.zeros((2,4,2)), 'cost':np.zeros((2,4,2)), 'budget':np.ones(4)}
        z['cost'][1,:,0]=2
        z['cost'][1,:,1]=1
        v=eval_metrics(np.full((1,4),.25),z)
        np.testing.assert_allclose(v[0,:,0,2],25)
        np.testing.assert_allclose(v[0,:,1,6],12.5)
        np.testing.assert_allclose(v[0,:,1,4],.75)
    def test_future_does_not_affect_selector(self):
        rng=np.random.default_rng(3)
        trial=lambda:dict(r=rng.integers(0,2,(2,256,20)),cost=rng.integers(0,10,(2,256,20)),
                          budget=rng.uniform(1,10,256),length=rng.integers(1,76,(2,256,20)))
        pred,_=fit(trial(),'E13')
        z=trial()
        before=pred(*prep('E13',z))[0]
        for field in ['r','cost','length']:
            z[field][1]=999
            z[field][0,:,5:]=-999
        after=pred(*prep('E13',z))[0]
        np.testing.assert_array_equal(before,after)
        np.testing.assert_allclose(before[[i for i,m in enumerate(METHODS) if m.endswith('25')]].mean(1),.25)

if __name__=='__main__':unittest.main()
