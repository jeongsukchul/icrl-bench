import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import room_direction as r

class Test(unittest.TestCase):
    def test_revisit(self):
        # 0,0 -> 1,0 -> 1,1 -> 2,1 -> 2,0. Avoid 1,0, then ignore filter after hit.
        c=np.repeat(np.array([0,2,0,3,1,4],np.uint8)[:,None],8,1)
        c[4]=[1,2,4,3,0,1,1,1]
        c[5,1]=0
        idx=np.array([0,0,0,0,4,8],np.uint8).reshape(1,1,1,-1)
        def run():
            return r.replay(4,np.zeros((1,1,1,2),int),np.array([[3,0]]),np.array([0,2,0,3,0,4]).reshape(idx.shape),
                np.array([0,0,0,0,1,1],bool).reshape(idx.shape),c.reshape(*idx.shape,8),idx)
        self.assertEqual(run().item(),1)
        idx[...,4]=0
        with self.assertRaises(AssertionError):run()
    def test_uniform_and_rotation(self):
        from direction_gpu import build
        raw=np.zeros((2,1,32,10,8),np.uint8)
        with self.assertRaises(AssertionError):r.verify_candidates(raw,raw,1,42,1)
        b=dict(world=np.zeros((1,2),np.int32))
        starts=np.zeros((2,1,16,2),np.int32)
        f=build(b,2,'Uniform')
        values=[[] for _ in range(5)]
        from direction_rules import rotations
        for seed in (42,10042):
            for slot,x in zip(values,f({},1,starts,seed,rotations(seed,20,32))):
                slot.append(np.asarray(x).reshape(2,1,16,*x.shape[1:]))
        a,y,c,i,u=[np.concatenate(t,axis=2) for t in values]
        r.verify_candidates(u,c,2,42,1)
        r.replay(2,np.concatenate([starts]*2,2),b['world'],a,y,c,i)
        self.assertTrue((i==8).any())
    def test_decision(self):
        t=dict(mean=2.,lo=1.,hi=3.,seeds=[1.,2.,3.])
        q={'FM8Native-'+c+'/score':t for c in ['FM8Rotate','Uniform']}
        data={'Hard':{'ID':q,'OOD':q}}
        self.assertIn('not entered',r.verdict({'Hard':{'ID':q,'OOD':{k:dict(v,mean=0.5) for k,v in q.items()}}}))
        b=dict(t)
        for c in ['DPTNative','ASTEROIDNative','PointNative','Gaussian8Native']:
            q['FM8Native-'+c+'/score']=b
        self.assertEqual(r.verdict(data).count('supported'),2)
        b.update(mean=-1,hi=0)
        self.assertIn('not met',r.verdict(data))
    def test_full_tables(self):
        v={(d,s):{m+'/'+k:np.zeros((2,4,3)) for m in r.ARMS for k in ('hit','score','available','changed')} for d,s in r.keys}
        with TemporaryDirectory() as t,patch.object(r,'D',Path(t)),patch.object(r,'report') as rep,patch.object(r,'log'):
            r.finish(v)
            self.assertEqual(len(rep.call_args.args[-1]()),66)
            self.assertIn('not met',rep.call_args.args[2])
