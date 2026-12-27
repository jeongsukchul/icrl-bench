import unittest
import numpy as np
import room_temporal as p

class TemporalTest(unittest.TestCase):
    def test_count(self):
        self.assertEqual(len(set(p.paths())),78)
        for k in p.keys:p.bank(*k)
        r=np.array([[0,1,1,0],[0,0,0,1],[0,0,0,0],[1,0,1,0]],bool)
        p.eq(p.eligible(r),[2,4,4,1])
    def test_gate(self):
        q={'FM8counts':[31]*3,'FM8goals':22}
        k='FM8Hold-Base/'
        q[k+'window']=dict(mean=4,lo=2,hi=5,seeds=[4]*3)
        q[k+'score']=dict(mean=1,lo=.02,hi=2)
        stats={'Hard':{'ID':q,'OOD':q}}
        self.assertTrue(p.verdict(stats).startswith('supported'))
        q[k+'window'].update(mean=2,hi=3)
        self.assertTrue(p.verdict(stats).startswith('rejected'))
        q['FM8counts'][2]=20
        self.assertTrue(p.verdict(stats).startswith('on hold'))
    def test_shapes(self):
        import jax
        from flax.serialization import msgpack_restore
        from temporal_gpu import build
        b=p.bank(10,42)
        for m in p.KINDS:
            par=msgpack_restore(b[m].tobytes())
            if m not in p.KINDS[:2]:par.update(msgpack_restore(b['Fit'+m.rstrip('8')].tobytes()))
            out=jax.eval_shape(build(b,10,m),par,0,b['starts'][:,:,:16],2039901396)
            self.assertEqual(out[0].shape,(640,100))
            self.assertEqual(out[2].shape[:2],(640,32))
    def test_summary(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        with TemporaryDirectory() as tmp,patch.object(p,'D',p.Path(tmp)),patch.object(p,'report'),patch.object(p,'log'):
            values={}
            for key in p.keys:
                mask=np.ones((2,20,48),bool)
                v={k+'eligible':mask for k in p.KINDS}
                v.update({m+'/'+k:mask*1. for m in p.ARMS for k in ['score','streak','window','hit','motion']})
                values[key]=v
            p.finish(values)
            self.assertEqual(len(p.read(p.D/'entries.json')),78)
