import unittest
import numpy as np
import room_persistence as p

class PersistenceTest(unittest.TestCase):
    def test_replay(self):
        r=np.array([[1,0,1,1,0],[1,0,0,0,1],[0,0,0,1,1],[1,1,0,1,1]],bool)
        a=np.ones_like(r,dtype='u1')
        p.eq(p.trigger(r),[4,5,5,2])
        p.eq(p.replay(a,r),[[1,1,1,1,-1],[1]*5,[1]*5,[1,1,-1,-1,-1]])
    def test_streak(self):
        from itertools import product
        for bits in product([False,True],repeat=8):
            w=np.array(bits+(False,)*24)
            z=p.measures(w)
            parts=''.join(str(int(x)) for x in bits).split('0')
            self.assertEqual(z['streak'],len(parts[0]))
            self.assertEqual(z['reentry'],len(next(filter(bool,parts[1:]),'')))
            self.assertEqual(z['recovered'],sum(bits)-len(parts[0]))
        self.assertEqual(p.measures(np.ones(32,bool))['exit'],0)
    def test_gate(self):
        q={}
        for k in 'AF':
            q[k+'counts']=[31]*3
            q[k+'goals']=22
            for t in ['window','streak']:q[k+'ASTEROID-FM8/'+t]=dict(lo=1,mean=5,hi=9,seeds=[1,5,9])
        st={'Hard':{'OOD':q}}
        self.assertTrue(p.verdict(st).startswith('supported'))
        q['FASTEROID-FM8/window'].update(hi=3,mean=2,seeds=[1,2,3])
        self.assertTrue(p.verdict(st).startswith('rejected'))
        q['Fcounts'][0]=29
        self.assertTrue(p.verdict(st).startswith('on hold'))
        self.assertEqual(len(set(p.paths())),60)
    def test_shapes(self):
        import jax
        from flax.serialization import msgpack_restore
        from persistence_gpu import build
        b=p.bank(10,42)
        for m in p.KINDS:
            par=msgpack_restore(b[m].tobytes())
            if m not in p.KINDS[:2]:par.update(msgpack_restore(b['Fit'+m.rstrip('8')].tobytes()))
            out=jax.eval_shape(build(b,10,m),par,np.full((2,20,16,100),-1,np.int32),b['starts'][:,:,:16],2039801395)
            self.assertEqual(out[0].shape,(640,100))
