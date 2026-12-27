"""Synthetic checks for E366. No interaction or device use."""
import unittest
import numpy as np
from bar_candidates_report import decision, secondary, combine, METHODS
class Candidates(unittest.TestCase):
    def stats(self):
        return {s+'/'+k:dict(mean=2.,lo=0.1,hi=4.,seeds=[2.]*6) for s in ('ID','OOD')
                for k in ('Full-Fixed40','Full-Rank','Fixed40-CmdPair40_oracle2')}
    def test_exact_threshold(self):
        self.assertTrue(decision(self.stats()).startswith('supported'))
    def test_score_control(self):
        r=self.stats()
        r['OOD/Full-Rank']['lo']=0
        self.assertTrue(decision(r).startswith('on hold'))
        self.assertEqual(secondary(r),'supported')
    def test_splits_and_devices(self):
        for key in ('ID','V100','A6000'):
            r=self.stats()
            if key=='ID':r['ID/Full-Fixed40']['mean']=0
            else:
                r['OOD/Full-Fixed40']['seeds']=[0.]*4+[6.]*2 if key=='V100' else [3.]*4+[0.]*2
            self.assertTrue(decision(r).startswith('on hold'))
    def test_upper_bound(self):
        r=self.stats()
        x=r['OOD/Full-Fixed40'];x.update(mean=1.,hi=2.)
        self.assertTrue(decision(r).startswith('on hold'))
        x['hi']=1.999
        self.assertTrue(decision(r).startswith('rejected'))
    def test_tie_and_candidate_invariance(self):
        f=np.zeros((3,13))
        f[0,5]=3;f[1,7]=2
        b={m+'_gain':np.array([0,1,-1]) for m in METHODS[-4:]}
        r=combine(f,f,f,b)
        for m in METHODS[-4:]:
            np.testing.assert_array_equal(np.argsort(-r[m],kind='stable')[:,:2],[[5,0],[0,7],[0,1]])
if __name__=='__main__':unittest.main()
