from unittest import TestCase
import numpy as np
import alchemy_vote as m

class VoteTest(TestCase):
    def toy(self,truth,tails):
        moves=np.tile(np.arange(8)[None,:,None],(2,1,6))
        moves[1,0,0]=1
        moves[0,0,1]=5
        moves[1,0,2]=5
        args=(np.array([0,0,0,0,0,10,0,0]),moves,np.array([1,2]),np.tile(np.arange(8),(2,1)),np.zeros((2,3),int))
        return m.branch(*args,truth,1,np.array(tails),True)
    def test_early(self):
        z=self.toy(0,[0,38,57])
        np.testing.assert_allclose(z,[10,10,10,10,1,0,0,0,0,0])
    def test_last(self):
        z=self.toy(0,[0,76,78,79])
        np.testing.assert_allclose(z,[10,10,10,10,1,0,0,0,0,0])
    def test_changed(self):
        z=self.toy(1,[0,38,57])
        self.assertEqual(np.ptp(z[:4]),0)
        self.assertFalse(z[4:].any())
    def test_color_on_other_stone(self):
        moves=np.arange(8)[None,:,None].repeat(6,axis=2)
        moves[0,1,0]=5
        args=(np.array([0,0,0,0,0,10,0,0]),moves,np.array([1]),np.arange(8)[None,:],np.array([[0,1,0]]))
        # Prevent a profitable second pour. Prevent it on the last pour too.
        z=m.branch(*args,0,1,np.array([0,133]),True)
        np.testing.assert_allclose(z,[0,0,0,0,1,0,0,0,0,0])
        z=m.branch(*args,0,1,np.array([0,133,38,45]),True)
        np.testing.assert_allclose(z[:4],[0]*4)
        z=m.branch(*args,0,0,np.array([0]),True)
        self.assertFalse(z.any())
    def test_mode_tie(self):
        moves=np.tile(np.arange(8)[None,:,None],(2,1,6))
        moves[0,0,1]=5
        moves[1,0,2]=4
        args=(np.array([0,0,0,0,6,10,0,0]),moves,np.ones(2,int),np.tile(np.arange(8),(2,1)),np.zeros((2,3),int))
        # Two equally likely modes prefer different actions. Averaging choices
        # gives 5. Averaging predictions before choosing gives 10.
        z=m.branch(*args,0,1,np.array([0,38,57]),True)
        np.testing.assert_allclose(z,[5,10,5,5,1,1,0,0,0,1])
    def test_vote_ties_and_shared_plan(self):
        # Action 0 can win under different continuations. Action 1 has one shared win.
        table=np.array([[10,0,9],[0,10,9],[0,0,9]])
        v,p,a,h=m.aggregate_modes(table,np.array([0,0,1]))
        self.assertEqual([x.tolist() for x in (v,p,a,h)],[[0],[1],[0],[0,1]])
        table=np.array([[10,10,10,10],[10,8,8,8],[6,9,9,8]])
        v,p,a,h=m.aggregate_modes(table,np.array([0,1,2,2]))
        self.assertEqual(v.tolist(),[0])
        self.assertEqual(a.tolist(),[0,1,2])
        self.assertEqual(h.tolist(),[0,1,2])
    def test_gate(self):
        t={s:{k:dict(mean=.05,lo=.01,hi=.06) for k in ['strict','strict_plan','strict_approval','plan','approval','gain']} for s in ('ID','OOD')}
        self.assertTrue(m.decide(t).endswith('versus action approval supported'))
        t['OOD']['strict_plan']['mean']=0
        self.assertTrue(m.decide(t).endswith('versus action approval test not entered'))
        t['OOD']['gain']['hi']=.049
        self.assertIn('below threshold',m.decide(t))
        t['OOD']['strict']['mean']=19/m.N
        self.assertIn('on hold',m.decide(t))
    def test_draw(self):
        m.setup()
        from official_bank import tables,native
        for kind in ['bottleneck3','random_bottleneck']:
            for seed in [4,22,31,48,75]:
                r=tables(native('rotation_and_'+kind,seed))
                z=m.evaluate(m.prior,r,True)
                self.assertEqual(len(z['metrics']),len(m.KEYS))
                r['world'][:]=0
                np.testing.assert_array_equal(m.evaluate(m.prior,r,False)['trace'],z['trace'])
