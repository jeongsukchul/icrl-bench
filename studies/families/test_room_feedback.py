"""Regression checks for paired feedback controls and the registered decision."""
import unittest
import numpy as np
from feedback_paths import unvisited
from room_feedback import effects,verdict

class FeedbackTest(unittest.TestCase):
    def test_after_last_observation_not_seen(self):
        # At step one of the fifth episode only (1,0) has been reached.
        a=np.full((1,4,5,30),4,dtype=int)
        a[:,:,4,:2]=0
        b=dict(starts=np.zeros((1,4,5,2),int),actions=a,end=np.array([1]))
        goals=np.array([[0,0],[1,0],[2,0],[0,1]])
        np.testing.assert_array_equal(unvisited(3,b,goals),np.tile([2,0],(1,4,1)))
        b['end'][:]=2
        np.testing.assert_array_equal(unvisited(3,b,goals),np.tile([0,1],(1,4,1)))
        with self.assertRaises(AssertionError):unvisited(3,b,goals[:3])

    def test_matched_baseline_cancels(self):
        hit=np.array([20.,21.,31.,32.])
        miss=np.array([2.,3.,13.,14.])
        self.assertEqual(effects(hit)['previous'],11)
        self.assertEqual(effects(hit-miss)['previous'],0)

    def test_cutoff(self):
        for mean,lo,hi,seeds,expected in [
            (7,.1,8,[1,10,10],'supported'),(7,.1,9,[0,10,11],'on hold'),
            (7,0,9,[1,10,10],'on hold'),(6,3,6.99,[4,8,6],'rejected'),(6,3,7,[4,8,6],'on hold')]:
            self.assertTrue(verdict(dict(mean=mean,ci=[lo,hi],seeds=seeds)).startswith(expected))

if __name__=='__main__':unittest.main()
