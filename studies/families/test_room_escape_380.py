from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from escape_gpu_380 import build,parse_pilot
import room_escape_380 as r
import numpy as np
class Escape(TestCase):
    def test_paths(self):
        for d in (4,7):
            rng=np.random.default_rng(789)
            b=dict(world=rng.integers(d,size=(3,2),dtype=np.int32))
            starts=rng.integers(d,size=(2,3,16,2),dtype=np.int32)
            f=build(b,d,'Uniform')
            runs=[]
            for mode in (0,1):
                a,y,c,i,u=[np.asarray(x).reshape(2,3,16,*x.shape[1:]) for x in f({},mode,starts,103)]
                np.testing.assert_array_equal(c,u)
                count=r.replay(d,starts,b['world'],a,y,c,i,mode)
                self.assertGreater(count.sum(),0)
                runs.append((a,u,count))
                with self.assertRaises(AssertionError):r.replay(d,starts,b['world'],a,y,c,i,1-mode)
            np.testing.assert_array_equal(runs[0][1],runs[1][1])
            np.testing.assert_array_equal((runs[0][0]!=runs[1][0]).any(-1),runs[0][2]>0)
    def test_verdict(self):
        val=dict(mean=2.,lo=1.,hi=3.,seeds=[2.]*3)
        q={r.PRIMARY+'/'+k:val for k in ('hit','score')}
        data={'Hard':{'ID':q.copy(),'OOD':q}}
        for k in ('Uniform','DPT','ASTEROID','Point','Gaussian8'):
            for sp in ['ID','OOD']:data['Hard'][sp]['FM8Escape-'+k+'Escape/score']=val
        self.assertEqual(r.verdict(data).count('supported'),2)
        q[r.PRIMARY+'/hit']=dict(val,mean=1.9)
        self.assertIn('on hold',r.verdict(data))
        q[r.PRIMARY+'/hit']=dict(val,hi=1.9)
        self.assertIn('not entered',r.verdict(data))
        self.assertIn('below',r.verdict(data))
    def test_pilot(self):
        self.assertEqual(parse_pilot('test\nE380_PROOF='+'a'*64),'a'*64)
        with self.assertRaises(ValueError):parse_pilot('E357_PROOF='+'c'*64)
    def test_tables(self):
        v={(d,s):{m+'/'+k:np.zeros((2,4,3)) for m in r.ARMS for k in ('hit','score','available','changed')} for d,s in r.keys}
        with TemporaryDirectory() as t,patch.object(r,'D',Path(t)),patch.object(r,'report') as rep,patch.object(r,'log'):
            r.finish(v)
            self.assertEqual(len(rep.call_args.args[-1]()),72)
            self.assertIn('below',rep.call_args.args[2])
