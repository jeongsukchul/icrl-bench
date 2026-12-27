import unittest
from bar_fusion_report import decision, secondary, combine, pairing, inputs, np, SEEDS

class FusionTest(unittest.TestCase):
    def setUp(self):
        self.r={t+'/'+k:dict(mean=3.,lo=.01,hi=5.,seeds=[3.]*6) for t in ['ID','OOD'] for k in ['Fixed40-CmdPair40','Fixed40-CmdPair50','Fixed40-DPTMaskCmd','Motion-Fixed40']}
    def test_primary(self):
        self.assertTrue(decision(self.r).startswith('supported'))
        for key,field,value in [('ID/Fixed40-CmdPair40','mean',0.),('OOD/Fixed40-CmdPair40','lo',0.),
                                ('OOD/Fixed40-CmdPair50','lo',0.),('OOD/Fixed40-DPTMaskCmd','lo',0.),
                                ('OOD/Fixed40-CmdPair40','seeds',[5]*4+[-1,-1])]:
            old=self.r[key][field]
            self.r[key][field]=value
            self.assertTrue(decision(self.r).startswith('on hold'))
            self.r[key][field]=old
        self.r['OOD/Fixed40-CmdPair40'].update(mean=2.,hi=3.)
        self.assertTrue(decision(self.r).startswith('on hold'))
        self.r['OOD/Fixed40-CmdPair40']['hi']=2.99
        self.assertTrue(decision(self.r).startswith('rejected'))
    def test_secondary(self):
        self.r['OOD/Motion-Fixed40']['mean']=2.
        self.assertEqual(secondary(self.r),'supported')
        self.r['OOD/Motion-Fixed40'].update(mean=1.,hi=2.)
        self.assertEqual(secondary(self.r),'on hold')
        self.r['OOD/Motion-Fixed40']['hi']=1.99
        self.assertEqual(secondary(self.r),'rejected')
        self.assertTrue(decision(self.r).startswith('supported'))
    def test_formula(self):
        e=np.zeros((3,13));c=np.ones_like(e);other=c*3
        a=combine(e,c,other,np.array([[.03,0],[0,.18],[.3,.1]]))
        np.testing.assert_allclose(a['Fixed40'],.4)
        np.testing.assert_allclose(a['CmdPair40'],1.8)
        np.testing.assert_allclose(a['CmdPair50'],2.)
        np.testing.assert_allclose(a['Motion'][:,0],[0,.5,1])
        np.testing.assert_allclose(a['Reverse'][:,0],[1,.5,0])
    def test_pair_reassignments(self):
        times=np.array([[1,3],[1,3],[1,4],[1,5],[8,5],[8,5],[8,5],[8,6]])
        self.assertEqual(pairing(times),[3,2,3,0])
        self.assertEqual(pairing(np.ones((4,2))),[0,0,0,4])
    def test_seeds(self):
        for s in SEEDS:
            self.assertIn(s^1,SEEDS)
            self.assertEqual((s^1)>=94,s>=94)
        for i in range(0,1024,4):
            worlds=[inputs('ID',i+j) for j in range(4)]
            self.assertEqual(len(set(tuple(q) for _,q in worlds)),1)
            self.assertEqual(len(set(z for z,_ in worlds)),4)
            for j,(z,q) in enumerate(worlds):
                w,y=inputs('OOD',i+j)
                self.assertEqual(w,z)
                np.testing.assert_array_equal(y[1:],q[1:])
