import unittest
import numpy as np
import alchemy_scarcity as a
from scarcity_public import plan

class ScarcityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver=a.build(None)
    def test_gate(self):
        ok=dict(mean=.05,lo=.01,hi=.09,seeds=[.05]*3)
        st={sp:{'FM/'+k:ok.copy() for k in ['C','J','A-U','A-I','A-W','A-F','A-Z']} for sp in a.SPLITS}
        self.assertIn('contribution of estimated history supported',a.decision(st))
        st['OOD']['FM/A-F'].update(lo=0,hi=.05)
        self.assertIn('selection on hold',a.decision(st))
        st['OOD']['FM/J'].update(hi=.049)
        self.assertNotIn('selection',a.decision(st))
        self.assertIn('prediction below threshold',a.decision(st))

    def test_public(self):
        # Three stones score 1 each. Only the first color can turn one into a 15.
        q=np.zeros((2,41),np.float32)
        q[:,3:15:5]=1/3
        q[:,15:39:2]=-1
        q[:,15]=-2/3
        h=np.zeros((2,180,83),np.float32)
        h[:,:,:41]=q[:,None]
        h[0,0,41+2]=1
        h[0,1,3]=1
        h[1,19,41+2]=1
        h[1,20,3]=1
        z=plan(self.solver,h,q)
        np.testing.assert_array_equal(z['actual'][:,0],[17,3])
        np.testing.assert_array_equal(z['inventory'][:,0],[3,3])
        np.testing.assert_array_equal(z['free'][:,2],[31,3])
        np.testing.assert_array_equal(z['cost'][:,0],[14,0])
        np.testing.assert_equal(z['cost'][:,1:],0)
    def test_tie(self):
        p=np.eye(3)[None,None]
        np.testing.assert_array_equal(a.choose(p,np.array([[[1,2,2]]])),[[[0,.5,.5]]])
        self.assertEqual(len(set(a.paths())),50)
    def test_shapes(self):
        import jax
        from flax.serialization import msgpack_restore
        from selection_gpu import probability,B
        shapes=lambda *x:jax.ShapeDtypeStruct(x,np.float32)
        for m in a.BASE:
            out=jax.eval_shape(probability(m),msgpack_restore(a.model(52,m).read_bytes()),
                shapes(B,180,83),shapes(B,41),1)
            self.assertEqual(out['pi'].shape,(B,1 if m in a.BASE[:3] else 16,40))
            if 'z' in out:self.assertEqual(out['z'].shape,(B,16,69))
