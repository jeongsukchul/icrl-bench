import unittest
import numpy as np
import alchemy_reveal as a

class RevealTest(unittest.TestCase):
    def test_gate(self):
        st={sp:{'FM/conditional_Z':dict(mean=.5,lo=.01,hi=.9,seeds=[.1]*3,support=True)} for sp in a.SPLITS}
        self.assertIn('supported',a.decision(st))
        st['OOD']['FM/conditional_Z']['lo']=0
        self.assertIn('on hold',a.decision(st))
        st['OOD']['FM/conditional_Z']['hi']=.49
        self.assertIn('below threshold',a.decision(st))
        st['ID']['FM/conditional_Z']['support']=False
        self.assertIn('on hold',a.decision(st))
        self.assertEqual(len(a.paths()),24)

    def test_match(self):
        tok=np.zeros((8,40,83))
        tok[2,0,0]=1
        tok[0,21,0]=1
        tok[4,38,0]=1
        ix,f=a.match(tok,4)
        np.testing.assert_array_equal(ix,[1,3,2,0,5,6,7,4])
        np.testing.assert_array_equal(f,[1,0,0,1,1,0,0,1])

    def test_equal(self):
        z={'diverged':np.ones((2,4),bool)}
        for arm in a.arms('FM')+('noise',):
            for name,d in [('reward',20),('action',20),('z',69),('prob',40)]:
                z[arm+'_'+name]=np.ones((2,4,d))/d
        m=a.metrics(z,'FM',np.zeros((4,69)))
        for k,v in m.items():np.testing.assert_array_equal(v,1 if k=='rate' else 0)

    def test_trace(self):
        from reveal_gpu import branches,collector
        import jax
        from flax.serialization import msgpack_restore
        w=a.flat(dict(np.load(a.out(349)/'ID.npz')),True)
        b=a.B
        for m in a.BASE:
            p=msgpack_restore(a.model(52,m).read_bytes())
            shapes=lambda *x:jax.ShapeDtypeStruct(x,np.float32)
            if m in a.BASE[:2]:
                tok=jax.eval_shape(collector(),p,w,jax.random.PRNGKey(1))
                self.assertEqual(tok.shape,(b,40,83))
            r=jax.eval_shape(branches(m),p,w,shapes(b,40,83),np.arange(b),np.arange(b),jax.random.PRNGKey(1),shapes(21,64,69))
            self.assertEqual(r[0].shape,(b,20))
