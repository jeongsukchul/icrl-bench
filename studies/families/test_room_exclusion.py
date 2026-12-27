import unittest
import numpy as np
import room_exclusion as r
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path

class Tests(unittest.TestCase):
    def test_no_initial_exclusion_and_no_posthit(self):
        # Start at origin, stand still on failure, then reach the goal.
        pos=np.zeros((1,1,1,2),int)
        a=np.array([4,0,1]).reshape(1,1,1,3)
        rw=a==0
        cells=np.ones(a.shape+(16,),np.uint16)
        cells[...,0]=0
        for mode,flag in enumerate([0,1,16]):
            drop=np.array([0,flag,0],np.uint8).reshape(a.shape)
            test=lambda:r.replay(2,pos,np.array([[1,0]]),a,rw,cells,drop,mode)
            np.testing.assert_array_equal(test().ravel(),[0,1,0])
            drop[...,0]=1
            with self.assertRaises(AssertionError):test()
    def test_pilot(self):
        from exclusion_gpu import parse_pilot
        text="Skipped CUDA versions constraints check\nE355_PROOF="+"f"*64+"\n"
        self.assertEqual(parse_pilot(text),"f"*64)
        for bad in ["f"*64,text+text,text.strip()[:-1]]:
            with self.assertRaises(ValueError):parse_pilot(bad)
    def test_rule(self):
        t=dict(mean=2.,lo=1.,hi=3.,seeds=[1.,2.,3.])
        q={'FM8Reject-FM8'+m+'/hit':t for m in ['Shift','Base']}
        data={'Hard':{'ID':q,'OOD':q}}
        for value,expected in [(2,'supported'),(1,'on hold'),(0,'below practical size')]:
            t.update(mean=value,hi=value+1,lo=value-1)
            self.assertTrue(r.verdict(data).startswith(expected))
    def test_pipeline_tables(self):
        v={(d,s):{m+'/'+k:np.zeros((2,4,3)) for m in r.ARMS for k in ('hit','score','available','replaced')} for d,s in r.keys}
        with TemporaryDirectory() as t,patch.object(r,'D',Path(t)),patch.object(r,'report') as rep,patch.object(r,'log'):
            r.finish(v)
            self.assertEqual(len(rep.call_args.args[-1]()),54)
            self.assertIn('below',rep.call_args.args[2])
if __name__=='__main__':unittest.main()
