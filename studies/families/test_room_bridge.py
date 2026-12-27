"""CPU-only checks for the matched-history diagnostic."""
import unittest
import numpy as np
from room_bridge import effects, validate, verdict
from bridge_paths import make

class BridgeTest(unittest.TestCase):
    def test_replay_and_reject_unpaired_actions(self):
        goals=np.array([[1,0],[0,2],[1,1],[4,4],[2,3]])
        def build():return make(5,42,goals,2026125335)
        data=build()
        validate(5,data)
        for key,arr in build().items():
            np.testing.assert_array_equal(data[key],arr)
        data['actions'][0,0,4,0]=(int(data['actions'][0,0,4,0])+1)%5
        with self.assertRaises(AssertionError):validate(5,data)

    def test_factor_order(self):
        # OO, OU, UO, UU. No dependence on current start in the first example.
        for vals,target in [([5,5,8,8],(3,0,3,0)),([1,3,1,3],(0,2,2,0)),([1,2,3,6],(3,2,5,2))]:
            v=effects(np.array(vals))
            self.assertEqual(tuple(v[k] for k in ['previous','current','total','interaction']),target)

    def test_preregistered_cutoffs(self):
        for mean,lo,hi,seeds,expected in [
            (7,.1,8,[1,10,10],'supported'),(7,.1,9,[0,10,11],'on hold'),
            (7,0,9,[1,10,10],'on hold'),(6,3,6.99,[4,8,6],'rejected'),(6,3,7,[4,8,6],'on hold')]:
            self.assertTrue(verdict(dict(mean=mean,ci=[lo,hi],seeds=seeds)).startswith(expected))

if __name__=='__main__':unittest.main()
