import unittest
import numpy as np
import alchemy_continuity as a
class ContinuityTest(unittest.TestCase):
    def test_gate(self):
        st={sp:{'FM_H-'+k:dict(mean=.5,lo=.01,hi=.9,seeds=[.1]*3) for k in ['FM_B','FM_T','FM_R','DPT_R','ASTEROID_R']} for sp in a.SPLITS}
        self.assertIn('action selection supported',a.decision(st))
        st['OOD']['FM_H-DPT_R']['hi']=.49
        self.assertIn('action selection below threshold',a.decision(st))
        st['OOD']['FM_H-FM_T']['hi']=.5
        st['OOD']['FM_H-FM_T']['lo']=0
        self.assertIn('on hold · follow-up test not entered',a.decision(st))
        st['OOD']['FM_H-FM_B']['hi']=.49
        self.assertIn('below threshold · follow-up test not entered',a.decision(st))
    def test_assign(self):
        p=np.broadcast_to(np.eye(16),(60,16,16))
        q=np.broadcast_to(np.arange(16),(60,16))
        first,ids=a.assign(p,q,17,0)
        for k in ['H','B','T']:np.testing.assert_equal(first[k],15)
        np.testing.assert_equal(ids['H'],15)
        np.testing.assert_equal(ids['T'][:,1],ids['B'][:,1])
        np.testing.assert_equal(ids['T'][:,1:].ptp(axis=1) if hasattr(ids['T'],'ptp') else np.ptp(ids['T'][:,1:],axis=1),0)
        self.assertTrue(first['R'].mean()>12)
        self.assertEqual(len(a.paths()),24)
    def test_trace(self):
        from continuity_gpu import continuation
        import jax
        from flax.serialization import msgpack_restore
        from recovery_gpu import flat
        w=flat(dict(np.load(a.out(347)/'ID.npz')),True)
        b=a.B
        for m in a.BASE:
            p=msgpack_restore(a.model(52,m).read_bytes())
            z=np.zeros((b,16,69) if m in a.BASE[2:] else (b,1,0),np.float32)
            r=jax.eval_shape(continuation(),p,w,np.zeros((b,180,83),np.float32),z,np.zeros(b,np.int32),np.zeros((b,20),np.int32),jax.random.PRNGKey(1))
            self.assertEqual(r[0].shape,(b,20))
