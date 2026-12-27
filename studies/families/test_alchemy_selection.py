import unittest
import numpy as np
import alchemy_selection as a

class SelectionTest(unittest.TestCase):
    def test_gate(self):
        ok=dict(mean=.05,lo=.01,hi=.09,seeds=[.05]*3)
        st={sp:{'FM/'+k:ok.copy() for k in ['A-U','A-W','O-U','A-Z']} for sp in a.SPLITS}
        self.assertIn('selection supported',a.decision(st))
        st['OOD']['FM/A-W'].update(lo=0,hi=.05)
        self.assertTrue(a.decision(st).startswith('on hold'))
        st['OOD']['FM/A-W'].update(hi=.049)
        self.assertIn('not entered',a.decision(st))
        st['OOD']['FM/O-U'].update(hi=.03)
        self.assertIn('upper bound',a.decision(st))

    def test_public(self):
        h=np.zeros((2,180,83))
        q=np.zeros((2,41))
        q[:,15:39:2]=-1
        q[:,19]=0
        q[:,0]=q[:,10]=1
        h[:,0,41+15]=1
        h[:,1,8]=1
        h[:,19,41+15]=1
        h[:,20,8]=-1
        h[1,0,5]=1
        expected=np.zeros((2,40))
        expected[0,17]=1
        expected[1,4]=expected[1,30]=1
        np.testing.assert_array_equal(a.response(h,q),expected)
    def test_tie(self):
        p=np.eye(3)[None,None]
        np.testing.assert_array_equal(a.choose(p,np.array([[[1,2,2]]])),[[[0,.5,.5]]])
        self.assertEqual(len(set(a.paths())),44)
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
