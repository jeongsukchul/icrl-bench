import unittest
from bar_commands_report import decision
from bar_commands import inputs, np, SEEDS

class TestCommandDecision(unittest.TestCase):
    def setUp(self):
        self.main=dict(mean=5.,lo=1.,hi=9.,seeds=[6.]*4+[3.]*2)
        self.base=dict(mean=5.,lo=1.)
        self.stats={'OOD/primary':self.main,'ID/primary':dict(mean=.5),'OOD/DPTMaskCmd-DPTMask':self.base}

    def test_support_inclusive_size(self):
        self.assertTrue(decision(self.stats).startswith('supported'))

    def test_rejection_boundary(self):
        self.main.update(mean=2.,lo=-1.,hi=5.)
        self.assertTrue(decision(self.stats).startswith('on hold'))
        self.main.update(hi=4.99)
        self.assertTrue(decision(self.stats).startswith('rejected'))

    def test_guard_conditions(self):
        for obj,key,val in [(self.main,'lo',0.),(self.base,'mean',4.9),(self.base,'lo',0.),
                            (self.stats['ID/primary'],'mean',0.),(self.main,'seeds',[7.5]*4+[0.,0.]),
                            (self.main,'seeds',[0.]*4+[15.,15.])]:
            with self.subTest(key=key,val=val):
                old=obj[key]
                obj[key]=val
                self.assertTrue(decision(self.stats).startswith('on hold'))
                obj[key]=old

    def test_matched_worlds(self):
        self.assertEqual(len(set(SEEDS)),6)
        for i in range(0,256,2):
            z,x=inputs('ID',i)
            w,y=inputs('OOD',i)
            self.assertEqual(z,w)
            self.assertLess(abs(x[0]),.075)
            self.assertGreater(abs(y[0]),.075)
            np.testing.assert_array_equal(x[1:],y[1:])
            for sp in ('ID','OOD'):
                k,h=inputs(sp,i+1)
                np.testing.assert_array_equal(h,inputs(sp,i)[1])
                self.assertGreater(k*z,0.)
                self.assertNotEqual(k,z)
