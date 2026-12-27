import unittest
import numpy as np
import alchemy_signal as a
class CodeTest(unittest.TestCase):
    def test_gate(self):
        s=dict(mean=.05,seeds=[.04,.06,.05],lo=.01,hi=.10)
        t=dict(mean=.01,seeds=[.01,.01,.01],lo=-.01,hi=.04)
        st={'ID':{'FM/S':s,'FM/T':t},'OOD':{'FM/S':s,'FM/T':t,'FM/P':dict(lo=.5)}}
        self.assertEqual(a.decision(st),'FM sample readout S supported · ground-truth-code policy use T below threshold')
        t['hi']=.05
        self.assertTrue(a.decision(st).endswith('on hold'))
        st['OOD']['FM/P']['lo']=.49
        self.assertTrue(a.decision(st).startswith('on hold'))
    def test_nearest_and_null(self):
        bank=np.random.default_rng(0).normal(size=(a.G,a.N,69))
        d=np.random.default_rng(1).integers(-5,6,(a.G,a.N,40))
        d=d*a.N-d.sum(1,keepdims=True)
        for match in [True,False]:
            z=bank if match else np.broadcast_to(bank[:,:1],bank.shape)
            v,h=a.decode(bank,d,z[None,:,:,None])
            if match:
                np.testing.assert_allclose(v[0],d.max(-1)/48)
                np.testing.assert_equal(h,1)
            else:
                np.testing.assert_allclose(v.mean(-1),0,atol=1e-12)
                np.testing.assert_allclose(h.mean(-1),1/48)
    def test_ties(self):
        self.assertEqual(a.score(np.array([2,2,1]),np.array([48,96,120])),1.5)
        self.assertEqual(len(set(a.paths())),44)
    def test_shapes(self):
        import jax
        from flax.serialization import msgpack_restore
        from signal_gpu import probability,B
        shapes=lambda *x:jax.ShapeDtypeStruct(x,np.float32)
        for m in a.BASE:
            out=jax.eval_shape(probability(m),msgpack_restore(a.model(52,m).read_bytes()),
                shapes(B,180,83),shapes(B,41),shapes(B,1,69),1)
            self.assertEqual(out['pi'].shape,(B,1 if m in a.BASE[:3] else 16,40))
            if 'z' in out:self.assertEqual(out['z'].shape,(B,16,69))
