from unittest import TestCase
from itertools import permutations
from room_adjacent_381 import measure,verdict,BVAL,COLS,np
class TestAdjacent(TestCase):
    def run_case(self,goal,acts,offers,rewards):
        h=len(acts)
        c=np.broadcast_to(np.array(offers),(1,1,1,h,8))
        x=measure(3,np.ones((1,1,1,2),int),np.array([goal]),np.array(acts),np.array(rewards,bool),c)
        return dict(zip(COLS,x.ravel()))
    def test_names(self):
        for l in range(1,6):
            for u in range(1,5):
                vals=[next((v for v in p[:l] if v<u),-1)==0 for p in permutations(range(5))]
                self.assertAlmostEqual(BVAL[u,l],np.mean(vals))
    def test_duplicate(self):
        x=self.run_case([1,2],[0],[0]*7+[2],[0])
        self.assertEqual((x['R'],x['P'],x['miss_present']),(.5,.25,1))
    def test_empty(self):
        x=self.run_case([1,2],[4],[4]*8,[0])
        self.assertEqual((x['P'],x['miss_absent'],x['exposed']),(0,1,1))
    def test_start(self):
        x=self.run_case([1,1],[0,1],[[0]*8,[1]*8],[0,1])
        self.assertEqual(x['exposed'],0)
        self.assertEqual(x['miss_far'],0)
    def test_far(self):
        self.assertEqual(self.run_case([2,2],[0],[0]*8,[0])['miss_far'],1)
    def test_decision(self):
        a=[2,1,3,1,2,3]
        self.assertTrue(verdict(a,[0,-1,1],a).startswith('supported'))
        self.assertTrue(verdict(a,a,a).startswith('on hold'))
        self.assertTrue(verdict([1,0,1.99,1,1,1],[0,-1,1],a).startswith('below practical'))
        self.assertTrue(verdict(a,[0,-1,1],[-1]).startswith('on hold'))
