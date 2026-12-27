import unittest
from bar_timing_report import decision, secondary, resampling, np, inputs, prev

class TimingTest(unittest.TestCase):
    def setUp(self):
        self.counts={'ID':[128,128,128],'OOD':[60,196,60]}
        self.stats={t+'/'+k:dict(mean=10.,seeds=[10]*6,lo=.1,hi=20.) for t in ['ID','OOD'] for k in ['I','same','different','same-SwapCmd']}
    def test_gates(self):
        self.assertTrue(decision(self.stats,self.counts).startswith('supported'))
        self.assertTrue(secondary(self.stats,self.counts))
        self.stats['OOD/same']['mean']=4.99
        self.assertFalse(secondary(self.stats,self.counts))
        self.assertTrue(decision(self.stats,self.counts).startswith('supported'))
        self.stats['OOD/I']['seeds']=[15]*4+[0,0]
        self.assertTrue(decision(self.stats,self.counts).startswith('on hold'))
    def test_boundaries(self):
        self.stats['OOD/I'].update(mean=4.,hi=10.)
        self.assertTrue(decision(self.stats,self.counts).startswith('on hold'))
        self.stats['OOD/I']['hi']=9.99
        self.assertTrue(decision(self.stats,self.counts).startswith('rejected'))
        self.counts['ID'][0]=59
        self.assertTrue(decision(self.stats,self.counts).startswith('on hold'))
    def test_masks(self):
        mask=np.arange(256)%3==0
        total,a,b=resampling(mask,1)
        for w in (total,a,b):np.testing.assert_allclose(w.sum(1),1)
        assert not np.any(a[:,~mask]) and not np.any(b[:,mask])
        np.testing.assert_allclose((b-a)@(~mask).astype(float),1)
    def test_pairs(self):
        for i in range(0,512,2):
            z,q=inputs('ID',i)
            self.assertNotEqual(z,prev.inputs('ID',i)[0])
            self.assertEqual(z,inputs('OOD',i)[0])
            np.testing.assert_array_equal(q,inputs('ID',i+1)[1])
            self.assertNotEqual(z,inputs('ID',i+1)[0])
