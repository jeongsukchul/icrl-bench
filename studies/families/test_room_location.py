import unittest
import numpy as np
import room_location as a

class LocationTest(unittest.TestCase):
    def test_gate(self):
        x={'FM8/Z/'+k:dict(mean=m,lo=.1,hi=m+1,seeds=[.5]*3) for k,m in [('direction',5),('return_pct',1)]}
        stats={'Hard':{'OOD':x}}
        self.assertTrue(a.verdict(stats).startswith('supported'))
        x['FM8/Z/return_pct']['seeds'][0]=0
        self.assertTrue(a.verdict(stats).startswith('on hold'))
        x['FM8/Z/direction']['hi']=4.99
        self.assertTrue(a.verdict(stats).startswith('below threshold'))
        self.assertEqual(len(set(a.paths())),96)

    def test_design(self):
        for d in (10,20):a.confirm(d)

    def test_trace(self):
        import jax
        from flax.serialization import msgpack_restore
        from location_gpu import build
        b=a.bank(10,42)
        make,goals,n,idx=build(b,10)
        np.testing.assert_array_equal(goals,goals[idx][idx])
        for m in a.KINDS:
            p=msgpack_restore(b[m].tobytes())
            if m not in a.KINDS[:2]:p.update(msgpack_restore(b['Fit'+m.rstrip('8')].tobytes()))
            out=jax.eval_shape(make(m),p,idx,idx)
            self.assertEqual(out[0].shape,(448,100))
            self.assertEqual(out[2].shape,(448,5))
