import unittest
import numpy as np
import alchemy_recovery as a
from unittest.mock import patch
class Recovery(unittest.TestCase):
    def test_sources(self):
        i=np.arange(a.B)
        same=a.sources('Same')[0];wrong=a.sources('Wrong')[0]
        np.testing.assert_array_equal(same//96,i//48)
        np.testing.assert_array_equal(same%48,i%48)
        np.testing.assert_array_equal(same[i^1],wrong)
        np.testing.assert_array_equal(a.sources('Z')[:2],(same,wrong))
        np.testing.assert_array_equal(a.sources('Read')[:2],(wrong,same))
        self.assertTrue(a.sources('Empty')[2])
    def test_visibility(self):
        with patch.object(a,'B',48), patch.object(a,'G',1):
            w={'moves':np.zeros((1,48,8,6),int),'stones':np.zeros((1,1,2,9,3),int),'pots':np.zeros((1,1,2,9,12),int)}
            w['moves'][0,47,0,0]=1
            x=np.zeros((48,9,20),int)
            x[:,8,19]=2
            self.assertTrue((a.partition(w,x)==2**48-1).all())
            x[:,8,19]=0
            x[:,8,18]=2
            np.testing.assert_array_equal(a.partition(w,x)[0],[2**47-1]*47+[2**47])
    def test_mass(self):
        masks=np.full((1,1,48),(1<<48)-1,np.uint64)
        ids=np.unique(np.r_[masks.ravel(),1<<np.arange(48,dtype=np.uint64),np.array([(1<<48)-1],np.uint64)])
        self.assertEqual(ids.dtype,np.uint64)
        values=np.array([1]*48+[24])
        self.assertEqual(a.unpack(masks,ids,values)['keep'].item(),.5)
        self.assertEqual(a.unpack(ids[:48][None,None],ids,values)['keep'].item(),1.)
    def test_stopping(self):
        q=dict(mean=.5,lo=.01,hi=.9,seeds=[.5]*3)
        x={'FM/keep_gain':q,'FM/Same-Own':dict(mean=.1,lo=-.2,hi=.3),'FM/Same-Wrong':q,'FM/Same-Empty':q}
        st=dict(ID=x,OOD=x)
        self.assertIn('gain from history itself: candidate',a.decision(st))
        x['FM/Same-Own']['lo']=.01
        self.assertTrue(a.decision(st).startswith('on hold'))
        x['FM/keep_gain']=dict(hi=.49)
        self.assertIn('collection value',a.decision(st))
