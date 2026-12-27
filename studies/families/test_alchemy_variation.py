import unittest
import itertools
import numpy as np
import alchemy_variation as a

class VariationTest(unittest.TestCase):
    def test_gate(self):
        ok=dict(mean=.05,lo=.01,hi=.09,seeds=[.05]*3)
        st={sp:{k:ok.copy() for k in ['FM/A-M','FM/A-R','FM-DPT/A-R','FM-ASTEROID/A-R']} for sp in a.SPLITS}
        self.assertIn('action selection supported',a.decision(st))
        st['OOD']['FM-DPT/A-R'].update(hi=.049)
        self.assertIn('action selection below threshold',a.decision(st))
        st['OOD']['FM/A-M'].update(lo=0,hi=.05)
        self.assertIn('on hold · follow-up test not entered',a.decision(st))
        st['OOD']['FM/A-M'].update(hi=.049)
        self.assertIn('below threshold · follow-up test not entered',a.decision(st))
    def test_exact(self):
        p=np.array([[.2,.2,.6,0.],[.5,.4,.1,0.]])
        mu=p.mean(0)
        score=np.array([-1,3,3,9])
        b,r,alpha=a.controls(p,score,4)
        direct=np.zeros(4)
        for draw in itertools.product(range(4),repeat=4):
            direct[max(draw,key=score.__getitem__)]+=mu[list(draw)].prod()
        np.testing.assert_allclose(r,direct)
        pseudo=(1-alpha)*mu+alpha*np.eye(4)
        np.testing.assert_allclose(b,direct@pseudo)
        np.testing.assert_allclose(mu@pseudo,mu)
        np.testing.assert_allclose(mu@((pseudo-mu)**2).sum(1),p.var(0).sum())
    def test_degenerate(self):
        p=np.array([[0.,0.,1.]])
        b,r,t=a.controls(p,np.array([1,0,0]))
        self.assertEqual(t,0)
        np.testing.assert_array_equal(b,r)
        b,r,t=a.controls(np.eye(3),np.array([0,0,0]))
        np.testing.assert_allclose(b,np.ones(3)/3)
        self.assertAlmostEqual(t,1)
        self.assertEqual(len(set(a.paths())),50)
