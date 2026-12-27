import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import room_frontier as r

class Test(unittest.TestCase):
    def test_revisit(self):
        # 0,0 -> 1,0 -> 1,1 -> 2,1 -> 2,0. Avoid 1,0, then ignore filter after hit.
        c=np.repeat(np.array([0,2,0,3,1,4],np.uint8)[:,None],8,1)
        c[4]=[1,2,4,3,0,1,1,1]
        c[5,1]=0
        idx=np.array([0,0,0,0,4,0],np.uint8).reshape(1,1,1,-1)
        def run():
            return r.replay(4,np.zeros((1,1,1,2),int),np.array([[3,0]]),np.array([0,2,0,3,0,4]).reshape(idx.shape),
                np.array([0,0,0,0,1,1],bool).reshape(idx.shape),c.reshape(*idx.shape,8),idx,3)
        self.assertEqual(run().item(),1)
        idx[...,4]=0
        with self.assertRaises(AssertionError):run()
    def test_decision(self):
        t=dict(mean=2.,lo=1.,hi=3.,seeds=[1.,2.,3.])
        q={'FM8Fresh-'+c+'/hit':t for c in ['FM8Base','FM8Local']}
        data={'Hard':{'ID':q,'OOD':q}}
        self.assertIn('not entered',r.verdict({'Hard':{'ID':q,'OOD':{k:dict(v,mean=1) for k,v in q.items()}}}))
        b=dict(t)
        for c in ['FM8Local','DPTFresh','ASTEROIDFresh','PointFresh','Gaussian8Fresh']:
            q['FM8Fresh-'+c+'/score']=b
        self.assertEqual(r.verdict(data).count('supported'),2)
        b.update(mean=-1,hi=0)
        self.assertIn('below',r.verdict(data))
    def test_full_tables(self):
        v={(d,s):{m+'/'+k:np.zeros((2,4,3)) for m in r.ARMS for k in ('hit','score','available','changed')} for d,s in r.keys}
        with TemporaryDirectory() as t,patch.object(r,'D',Path(t)),patch.object(r,'report') as rep,patch.object(r,'log'):
            r.finish(v)
            self.assertEqual(len(rep.call_args.args[-1]()),120)
            self.assertIn('below',rep.call_args.args[2])
