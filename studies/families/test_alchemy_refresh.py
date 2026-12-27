import unittest
import numpy as np
import alchemy_refresh as a
class RefreshTest(unittest.TestCase):
    def test_gate(self):
        st={sp:{'FM_F-FM_U':dict(mean=.5,lo=.01,hi=.9,seeds=[.1]*3),'FM/bound':dict(hi=.5)} for sp in a.SPLITS}
        self.assertIn('supported · cannot be excluded',a.decision(st))
        st['OOD']['FM_F-FM_U']['lo']=0
        self.assertIn('on hold',a.decision(st))
        st['OOD']['FM_F-FM_U']['hi']=.49
        self.assertIn('below threshold',a.decision(st))
        self.assertEqual(len(a.paths()),24)
    def test_surprise(self):
        tok=np.zeros((5,180,83))
        tok[1,0,43]=1
        tok[2,19,43]=1
        q=np.zeros((5,20,41))
        q[:3,1:,0]=1
        q[3,19:,0]=1
        q[4,18:,0]=1
        act=np.zeros((5,20),int)
        act[:3,0]=act[3,18]=act[4,17]=2
        np.testing.assert_array_equal(a.surprises(tok,q,act),[0,-1,0,-1,17])
    def test_bound(self):
        z=dict(query=np.zeros((2,4,20,41)),event=np.array([[-1,0,1,2]]*2))
        z['fixed']=np.broadcast_to([0.,1.],(2,4,20,2))
        z['fresh']=z['without_direct']=z['without_latent']=np.broadcast_to([1.,0.],(2,4,20,2))
        m=a.metrics(z,'FM')
        np.testing.assert_equal(m['bound'],18*(18*3+3))
        np.testing.assert_equal(m['event_refresh'][0],[0,1,1,1])
    def test_trace(self):
        from refresh_gpu import branches
        import jax
        from flax.serialization import msgpack_restore
        w=a.flat(dict(np.load(a.out(348)/'ID.npz')),True)
        b=a.B
        for m in a.BASE:
            p=msgpack_restore(a.model(52,m).read_bytes())
            for arm in a.arms(m):
                fn=branches(m)
                f=lambda *args:fn(*args,arm=='F')
                shapes=lambda *x:jax.ShapeDtypeStruct(x,np.float32)
                r=jax.eval_shape(f,p,w,shapes(b,180,83),shapes(20,b,69),jax.random.PRNGKey(1))
                self.assertEqual(r[0].shape,(b,20))
