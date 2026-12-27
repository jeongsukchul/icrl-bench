"""CPU-only synthetic tests for the two registered decision procedures."""
import numpy as np
import unittest
from probe import features, ridge, decision
from gate_eval import decide, bootstrap
from tables import evaluate,curve

class StudyTests(unittest.TestCase):
    def test_budget_is_per_episode(self):
        c=np.zeros((2,20))
        c[:,0]=[10,11]
        c[1,1]=11
        out=curve(evaluate(c*0,c,np.array([10,10])))
        self.assertAlmostEqual(out['cumulative_violation'][0],50.)
        self.assertAlmostEqual(out['cumulative_violation'][-1],5.)
        self.assertAlmostEqual(out['mean_cost'][-1],32/40)

    def test_no_future_outcome(self):
        r=np.zeros((256,20))
        r[0,1]=1
        r[1,2]=1
        seen=r.cumsum(1)>r
        e=np.zeros((256,20,8))
        e[...,0]=seen
        a=dict(h=np.zeros((256,20,64)),e=e,z=np.zeros((256,20,32)),
               reward=r,truth=np.ones((256,32)),layouts=np.ones((256,9,2)),
               seen=seen,budgets=np.arange(256))
        x,y,mask,keep,donor=features(a)
        self.assertTrue(mask[0,1])
        self.assertFalse(mask[0,2])
        self.assertFalse(keep[0,2])
        self.assertFalse(mask[:,0].any())
        self.assertFalse(mask[:,5:].any())
        self.assertTrue((seen==seen[donor,np.arange(20)])[keep].all())
        self.assertEqual(x['hz'].shape,(256,20,96))

    def test_constant_probe(self):
        x=np.ones((3,3,7))
        y=np.broadcast_to(np.arange(3)[:,None,None],(3,3,2))
        active=np.tri(3,dtype=bool)
        pred,_=ridge(x,y,active)
        np.testing.assert_allclose(pred(x*2),1.)

    def test_e19_control_has_priority(self):
        def test(upper,oracle):
            return decision([dict(student='goal',split='OOD',delta=v,high=upper,low=.01,s42=v,s43=v,s44=v)
                            for v in (2.,3.,oracle)],[dict(student='goal',fit_tasks=200,test_tasks=200)],'goal')
        self.assertTrue(test(4.,3.).startswith('on hold'))
        self.assertIn('rejected',test(4.,99.))
        self.assertEqual('on hold',test(5.,99.))

    def test_no_assignment_gain_for_constant_contrast(self):
        g=np.arange(5*24*3).reshape(5,24,3)*1.
        miss=g[:,:,0]%2==0
        a={'GG':g,'GF':g+2,'Gate':g+2*miss[...,None],'SpreadG':g}
        conf=bootstrap(a,miss,'ID')
        np.testing.assert_allclose(conf[:,0],0.,atol=1.e-12)

    def test_gate_hierarchy(self):
        a=[dict(split=sp,base=base,metric=m,delta=.6,high=.9,low=.1,
                s42=1,s43=1,s44=1,s45=1,s46=-1)
           for sp in ['ID','OOD'] for base in ('GG','GF','RandomRate','SpreadG') for m in ('R','C','V_pp')]
        stats=[dict(ratio_median=1.,clip_pct=1,invalid=0)]
        self.assertEqual(decide(a,stats)['FM added value'],'supported')
        stats[0]['ratio_median']=1.2
        self.assertEqual(decide(a,stats)['FM added value'],'variance contrast on hold')
        a[1]['delta']=1.1
        d=decide(a,stats)
        self.assertEqual(d['safety criterion'],'not met')
        self.assertEqual(d['FM added value'],'sequential test not entered')

if __name__=='__main__':unittest.main()
